"""Run a sequence-NN experiment (config key model.type = seqnn) on the same purged folds as run_exp.py.

    python tools/run_nn.py E0031 [--screen] [--holdout] [--no-full] [--device cuda]
Outputs match run_exp.py (metrics.json, artifacts/oof.parquet, holdout_pred.parquet, submission.csv, registry row).
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import UNITS, H  # noqa: E402
from src.features import unit_static, MAX_VOL  # noqa: E402
from src.folds import make_folds  # noqa: E402
from src.train import micro_auc, per_unit_auc  # noqa: E402
from src.nn import nn_channels, fit_predict_nn, fit_predict_unit_nn  # noqa: E402
from src.features import build_matrix  # noqa: E402
from tools.run_exp import load_data, find_exp, git_hash, hardware, register, EXP  # noqa: E402

NU = len(UNITS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", type=int, nargs="*", help="override the seeds of the config")
    ap.add_argument("--shuffle-seed", type=int, default=12345, help="seed of the label permutation of --shuffle-labels")
    ap.add_argument("--full-only", action="store_true",
                    help="skip CV: train on all training cases and write the test predictions only")
    ap.add_argument("--fold", type=int, choices=[2019, 2020, 2021, 2022],
                    help="run one CV fold (2022 = holdout) as its own job; combine with run_exp.py --merge")
    ap.add_argument("--forward", action="store_true",
                    help="with --fold: train only on the years before the fold; writes fwd_<year>.json and artifacts/fwd_<year>.npz")
    ap.add_argument("--shuffle-labels", choices=["cell", "cell_all"],
                    help="with --fold: leakage audit (1 seed), scoring uses the true labels. cell: training labels are "
                         "permuted cell by cell within each calendar year (each year keeps its ON rate, which a model "
                         "can still learn from year-level features); cell_all: permuted across all training cases "
                         "(expect about 0.5)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "4")))

    t0 = time.time()
    exp_dir = find_exp(a.exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    mcfg = cfg["model"]
    seeds = a.seeds if a.seeds else cfg.get("seeds", [0, 1, 2])
    if a.screen:
        seeds = seeds[:1]
    art = exp_dir / "artifacts"
    art.mkdir(exist_ok=True)
    D = load_data(ROOT / "data")
    S = unit_static(D["topology"])  # also fills MAX_VOL
    fit = fit_predict_nn
    if mcfg.get("type") == "unitnn":   # the tree features, as (case, unit, hour, feature)
        Xf, names = build_matrix(D["T"], S, cfg["features"]["groups"])
        X = Xf.reshape(len(D["T"]["P"]), NU, H, -1)
        del Xf
        fit = fit_predict_unit_nn
    else:
        X, names = nn_channels(D["T"], MAX_VOL, mcfg.get("channels_version", 1))
    drop = tuple(mcfg.get("drop_channel_prefixes", []))
    if drop:
        keep = [i for i, c in enumerate(names) if not c.startswith(drop)]
        X, names = X[:, :, keep], [names[i] for i in keep]
    Y = D["Y"].astype(np.float32)
    n_tr = len(Y)
    print(f"channels: {len(names)}, cases {len(X)}", flush=True)
    dev_idx, hold_idx, folds = make_folds(D["train_cases"]["starttime"])
    if a.screen:
        folds = [f for f in folds if f[2] == 2021]
    if a.forward:
        yrs = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
        folds = [(tr[yrs[tr] < y], va, y) for tr, va, y in folds]
    log = lambda s: print(s, flush=True)  # noqa: E731
    if a.fold:
        tr, va = (dev_idx, hold_idx) if a.fold == 2022 else next((f[0], f[1]) for f in folds if f[2] == a.fold)
        Ytr = Y[tr]
        if a.shuffle_labels:   # same permutation scheme as run_exp.py --shuffle-labels cell
            rng = np.random.default_rng(a.shuffle_seed)
            yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
            Ys = Y.copy()
            groups = [np.arange(len(Y))] if a.shuffle_labels == "cell_all" else [np.flatnonzero(yr == y_) for y_ in np.unique(yr)]
            for idx in groups:
                Ys[idx] = rng.permutation(Y[idx].reshape(-1)).reshape(Y[idx].shape)
            Ytr, seeds = Ys[tr], seeds[:1]
        preds, out = [], {"year": a.fold, "per_seed": {}}
        for s in seeds:
            p = fit(X[tr], Ytr, X[va], mcfg, s, a.device, log)
            preds.append(p.reshape(len(va), -1).astype(np.float32))
            out["per_seed"][str(s)] = micro_auc(Y[va], p)
            print(f"  fold {a.fold} seed {s}: auc={out['per_seed'][str(s)]:.5f} ({time.time() - t0:.0f}s)", flush=True)
        out["auc_seed_avg_pred"] = micro_auc(Y[va], np.mean(preds, 0))
        out.update({"runtime_min": (time.time() - t0) / 60, "hardware": hardware() + f" | device {a.device}",
                    "git_commit": git_hash(), "n_features": len(names), "features": names, "seeds": seeds})
        if a.shuffle_labels:
            (exp_dir / f"fold_{a.fold}_shuffle_{a.shuffle_labels}_p{a.shuffle_seed}.json").write_text(json.dumps(out, indent=1, default=str))
            return
        tag = "fwd" if a.forward else "fold"
        np.savez_compressed(art / f"{tag}_{a.fold}.npz", va=va, pred=np.stack(preds))
        (exp_dir / f"{tag}_{a.fold}.json").write_text(json.dumps(out, indent=1, default=str))
        return
    if a.full_only:
        cols = D["sample_cols"][1:]
        te = np.arange(n_tr, len(X))
        tp = np.mean([fit(X[:n_tr], Y, X[te], mcfg, s, a.device, log) for s in seeds], 0)
        sub = pd.DataFrame(np.clip(tp.reshape(len(te), -1), 0, 1), columns=cols)
        sub.insert(0, "Run No", D["test_cases"]["Run No"].to_numpy())
        sub.to_parquet(art / "test_pred.parquet")
        sub.to_csv(art / "submission.csv", index=False, float_format="%.6f")
        print("wrote submission", sub.shape, f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return
    res = {"folds": {}, "per_seed": {}}
    oof = {s: np.full((n_tr, NU, H), np.nan, np.float32) for s in seeds}
    for tr, va, year in folds:
        for s in seeds:
            tf = time.time()
            oof[s][va] = fit(X[tr], Y[tr], X[va], mcfg, s, a.device, log)
            res["per_seed"][f"{year}_s{s}"] = micro_auc(Y[va], oof[s][va])
            print(f"  fold {year} seed {s}: auc={res['per_seed'][f'{year}_s{s}']:.5f} ({time.time() - tf:.0f}s)",
                  flush=True)
        avg = np.mean([oof[s][va] for s in seeds], 0)
        res["folds"][year] = {"auc_seed_mean": float(np.mean([res["per_seed"][f"{year}_s{s}"] for s in seeds])),
                              "auc_seed_avg_pred": micro_auc(Y[va], avg)}
    years = [f[2] for f in folds]
    seed_cv = [np.mean([res["per_seed"][f"{y}_s{s}"] for y in years]) for s in seeds]
    res["cv_mean"] = float(np.mean(seed_cv))
    res["seed_std"] = float(np.std(seed_cv, ddof=1)) if len(seeds) > 1 else None
    va_all = np.concatenate([f[1] for f in folds])
    oof_avg = np.mean([oof[s] for s in seeds], 0)
    res["per_unit_auc"] = per_unit_auc(Y[va_all], oof_avg[va_all])
    print(f"CV mean {res['cv_mean']:.5f} seed_std {res['seed_std']} folds "
          + " ".join(f"{y}:{res['folds'][y]['auc_seed_mean']:.5f}" for y in years)
          + " | seed-avg " + " ".join(f"{y}:{res['folds'][y]['auc_seed_avg_pred']:.5f}" for y in years), flush=True)
    cols = D["sample_cols"][1:]
    df = pd.DataFrame(oof_avg[va_all].reshape(len(va_all), -1), columns=cols)
    df.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[va_all])
    df.to_parquet(art / ("oof_screen.parquet" if a.screen else "oof.parquet"))
    if a.holdout and not a.screen:
        hp = np.mean([fit(X[dev_idx], Y[dev_idx], X[hold_idx], mcfg, s, a.device, log) for s in seeds], 0)
        res["holdout_2022"] = micro_auc(Y[hold_idx], hp)
        res["holdout_per_unit"] = per_unit_auc(Y[hold_idx], hp)
        print(f"HOLDOUT 2022: {res['holdout_2022']:.5f}", flush=True)
        h = pd.DataFrame(hp.reshape(len(hold_idx), -1), columns=cols)
        h.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[hold_idx])
        h.to_parquet(art / "holdout_pred.parquet")
    if not a.no_full and not a.screen:
        te = np.arange(n_tr, len(X))
        tp = np.mean([fit(X[:n_tr], Y, X[te], mcfg, s, a.device, log) for s in seeds], 0)
        sub = pd.DataFrame(np.clip(tp.reshape(len(te), -1), 0, 1), columns=cols)
        sub.insert(0, "Run No", D["test_cases"]["Run No"].to_numpy())
        sub.to_parquet(art / "test_pred.parquet")
        sub.to_csv(art / "submission.csv", index=False, float_format="%.6f")
        print("wrote submission", sub.shape, flush=True)
    runtime = (time.time() - t0) / 60
    res.update({"runtime_min": runtime, "seeds": seeds, "screen": a.screen, "n_features": len(names),
                "features": names, "hardware": hardware() + f" | device {a.device}", "git_commit": git_hash(),
                "date": f"{dt.datetime.now():%Y-%m-%d %H:%M}"})
    (exp_dir / ("metrics_screen.json" if a.screen else "metrics.json")).write_text(json.dumps(res, indent=1, default=str))
    if not a.screen:
        register(exp_dir)
    print(f"done in {runtime:.1f} min", flush=True)


if __name__ == "__main__":
    main()
