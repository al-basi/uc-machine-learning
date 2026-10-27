"""Two-level stacking with nested purged year folds.

Level 1 = the features and model of an existing experiment (config key l1_exp).
For every outer split the level-1 model is
  * fitted with an inner leave-one-year-out loop on the outer training cases (7 day purge around the inner year),
    giving out-of-fold level-1 predictions for every outer training case, and
  * fitted on all outer training cases to predict the outer prediction cases.
Level 2 is trained only on the inner out-of-fold predictions and applied to the outer predictions, so no
prediction used to train level 2 was made by a model that saw that case's labels.

Outer splits: fold2019, fold2020, fold2021 (dev CV), holdout (train dev, predict 2022), full (train all, predict test).

    python tools/run_stack.py E0028 --stage l1 --split fold2021      # one split of level 1 (parallel jobs)
    python tools/run_stack.py E0028 --stage l2 [--screen] [--holdout] [--no-full]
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
from src.features import unit_static, build_matrix  # noqa: E402
from src.folds import make_folds, _near, GAP_DAYS  # noqa: E402
from src.train import case_rows, micro_auc, per_unit_auc  # noqa: E402
from src.models import make_model  # noqa: E402
from tools.run_exp import load_data, find_exp, git_hash, hardware, register, EXP  # noqa: E402

NU = len(UNITS)


def outer_splits(D):
    starts = D["train_cases"]["starttime"]
    dev_idx, hold_idx, folds = make_folds(starts)
    n_tr, n_te = len(D["train_cases"]), len(D["test_cases"])
    sp = {f"fold{y}": (tr, va) for tr, va, y in folds}
    sp["holdout"] = (dev_idx, hold_idx)
    sp["full"] = (np.arange(n_tr), np.arange(n_tr, n_tr + n_te))
    return sp


def inner_folds(starts, tr_idx):
    """Leave-one-year-out inside tr_idx with a GAP_DAYS purge around the held-out year."""
    st = pd.Series(pd.DatetimeIndex(starts)[tr_idx]).reset_index(drop=True)
    out = []
    for y in sorted(st.dt.year.unique()):
        va = (st.dt.year == y).to_numpy()
        near = _near(st, [y], GAP_DAYS)
        out.append((tr_idx[~va & ~near], tr_idx[va], y))
    return out


def l1_stage(cfg, exp_dir, split, D):
    l1 = yaml.safe_load((find_exp(cfg["l1_exp"]) / "config.yaml").read_text())
    S = unit_static(D["topology"])
    X, names = build_matrix(D["T"], S, l1["features"]["groups"], l1["features"].get("params", {}))
    Y = D["Y"]
    yrow = Y.reshape(-1).astype(np.float32)
    tr, pr = outer_splits(D)[split]
    seeds = cfg.get("l1_seeds", [0])
    model = make_model(l1["model"], names)
    t0 = time.time()
    inner = np.full((len(tr), NU * H), np.nan, np.float32)
    pos = {c: i for i, c in enumerate(tr)}
    for itr, iva, y in inner_folds(D["train_cases"]["starttime"], tr):
        ds = model.dataset(("inner", y), X[case_rows(itr)], yrow[case_rows(itr)], itr)
        p = np.mean([model.predict(model.fit(ds, s), X[case_rows(iva)], iva) for s in seeds], 0)
        inner[[pos[c] for c in iva]] = p.reshape(len(iva), NU * H)
        print(f"  {split} inner {y}: auc={micro_auc(Y[iva], inner[[pos[c] for c in iva]]):.5f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    assert not np.isnan(inner).any()
    ds = model.dataset(("outer",), X[case_rows(tr)], yrow[case_rows(tr)], tr)
    outer = np.mean([model.predict(model.fit(ds, s), X[case_rows(pr)], pr) for s in seeds], 0).reshape(len(pr), NU * H)
    art = exp_dir / "artifacts"
    art.mkdir(exist_ok=True)
    np.save(art / f"l1_{split}_train.npy", inner)
    np.save(art / f"l1_{split}_pred.npy", outer.astype(np.float32))
    msg = f"{split}: level-1 done in {(time.time() - t0) / 60:.1f} min"
    if pr.max() < len(Y):
        msg += f", outer level-1 auc={micro_auc(Y[pr], outer):.5f}"
    print(msg, flush=True)


def _shift(P, k):
    """Shift along the hour axis with edge padding: out[..., t] = P[..., t + k]."""
    idx = np.clip(np.arange(H) + k, 0, H - 1)
    return P[..., idx]


def l2_features(P, lags=(1, 2, 3, 6, 12, 24)):
    """P: (n, U, H) level-1 probabilities -> (n*U*H, F) level-2 matrix and names."""
    n = len(P)
    eps = 1e-5
    L = np.log(np.clip(P, eps, 1 - eps) / np.clip(1 - P, eps, 1 - eps))
    feats = [("l1_p", P), ("l1_logit", L)]
    for k in lags:
        feats += [(f"l1_lag{k}", _shift(P, -k)), (f"l1_lead{k}", _shift(P, k))]
    c = np.concatenate([np.zeros(P.shape[:-1] + (1,), np.float64), np.cumsum(P, -1)], -1)
    for w in (3, 7, 13, 25):
        lo = np.clip(np.arange(H) - w // 2, 0, H)
        hi = np.clip(np.arange(H) + (w - w // 2), 0, H)
        feats.append((f"l1_roll{w}", (c[..., hi] - c[..., lo]) / (hi - lo)))
    feats += [("l1_wk_mean", P.mean(-1, keepdims=True)), ("l1_wk_std", P.std(-1, keepdims=True)),
              ("l1_wk_rank", P.argsort(-1).argsort(-1) / (H - 1)),
              ("l1_day_mean", np.repeat(P.reshape(n, NU, 7, 24).mean(-1), 24, -1))]
    for u in range(NU):
        feats.append((f"l1_u{u}", P[:, u:u + 1, :]))
    plant = np.array([u.rsplit("_", 1)[0] for u in UNITS])
    pm = np.stack([P[:, plant == plant[u], :].mean(1) for u in range(NU)], 1)
    feats.append(("l1_plant_mean", pm))
    feats += [("unit_id", np.arange(NU)[None, :, None]), ("t", np.arange(H)[None, None, :]),
              ("hod", (np.arange(H) % 24)[None, None, :])]
    X = np.empty((n * NU * H, len(feats)), np.float32)
    for j, (_, a) in enumerate(feats):
        X[:, j] = np.broadcast_to(a, (n, NU, H)).reshape(-1)
    return X, [f for f, _ in feats]


def l2_stage(cfg, exp_dir, a, D):
    art = exp_dir / "artifacts"
    Y = D["Y"]
    sp = outer_splits(D)
    seeds = cfg.get("seeds", [0, 1, 2])
    if a.screen:
        seeds = seeds[:1]
    t0 = time.time()
    res = {"folds": {}, "per_seed": {}, "l1_exp": cfg["l1_exp"]}

    def run(split):
        tr, pr = sp[split]
        Ptr = np.load(art / f"l1_{split}_train.npy").reshape(len(tr), NU, H)
        Ppr = np.load(art / f"l1_{split}_pred.npy").reshape(len(pr), NU, H)
        Xtr, names = l2_features(Ptr)
        Xpr, _ = l2_features(Ppr)
        model = make_model(cfg["l2_model"], names)
        ds = model.dataset((split,), Xtr, Y[tr].reshape(-1).astype(np.float32), tr)
        out = {s: model.predict(model.fit(ds, s), Xpr, pr).reshape(len(pr), NU * H) for s in seeds}
        return out, Ppr.reshape(len(pr), NU * H)

    folds = ["fold2021"] if a.screen else ["fold2019", "fold2020", "fold2021"]
    oofs, va_all = [], []
    for split in folds:
        y = int(split[4:])
        out, l1p = run(split)
        va = sp[split][1]
        for s in seeds:
            res["per_seed"][f"{y}_s{s}"] = micro_auc(Y[va], out[s])
        avg = np.mean(list(out.values()), 0)
        res["folds"][y] = {"auc_seed_mean": float(np.mean([res["per_seed"][f"{y}_s{s}"] for s in seeds])),
                           "auc_seed_avg_pred": micro_auc(Y[va], avg), "l1_auc": micro_auc(Y[va], l1p)}
        print(f"  {split}: level-2 {res['folds'][y]['auc_seed_mean']:.5f} (level-1 {res['folds'][y]['l1_auc']:.5f}) "
              f"({time.time() - t0:.0f}s)", flush=True)
        oofs.append(avg)
        va_all.append(va)
    years = [int(f[4:]) for f in folds]
    seed_cv = [np.mean([res["per_seed"][f"{y}_s{s}"] for y in years]) for s in seeds]
    res["cv_mean"] = float(np.mean(seed_cv))
    res["seed_std"] = float(np.std(seed_cv, ddof=1)) if len(seeds) > 1 else None
    va_all = np.concatenate(va_all)
    oof = np.concatenate(oofs)
    res["per_unit_auc"] = per_unit_auc(Y[va_all], oof)
    print(f"CV mean {res['cv_mean']:.5f} seed_std {res['seed_std']} folds "
          + " ".join(f"{y}:{res['folds'][y]['auc_seed_mean']:.5f}" for y in years), flush=True)
    cols = D["sample_cols"][1:]
    if not a.screen:
        df = pd.DataFrame(oof, columns=cols)
        df.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[va_all])
        df.to_parquet(art / "oof.parquet")
    if a.holdout and not a.screen:
        out, l1p = run("holdout")
        hp = np.mean(list(out.values()), 0)
        hold = sp["holdout"][1]
        res["holdout_2022"] = micro_auc(Y[hold], hp)
        res["holdout_l1"] = micro_auc(Y[hold], l1p)
        res["holdout_per_unit"] = per_unit_auc(Y[hold], hp)
        print(f"HOLDOUT 2022: {res['holdout_2022']:.5f} (level-1 {res['holdout_l1']:.5f})", flush=True)
        df = pd.DataFrame(hp, columns=cols)
        df.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[hold])
        df.to_parquet(art / "holdout_pred.parquet")
    if not a.no_full and not a.screen:
        out, _ = run("full")
        tp = np.clip(np.mean(list(out.values()), 0), 0, 1)
        sub = pd.DataFrame(tp, columns=cols)
        sub.insert(0, "Run No", D["test_cases"]["Run No"].to_numpy())
        sub.to_parquet(art / "test_pred.parquet")
        sub.to_csv(art / "submission.csv", index=False, float_format="%.6f")
        print("wrote submission", sub.shape, flush=True)
    runtime = (time.time() - t0) / 60
    res.update({"runtime_min": runtime, "seeds": seeds, "screen": a.screen, "hardware": hardware(),
                "git_commit": git_hash(), "date": f"{dt.datetime.now():%Y-%m-%d %H:%M}"})
    (exp_dir / ("metrics_screen.json" if a.screen else "metrics.json")).write_text(json.dumps(res, indent=1, default=str))
    if not a.screen:
        register(exp_dir)
    print(f"done in {runtime:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--stage", choices=["l1", "l2"], required=True)
    ap.add_argument("--split")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--no-full", action="store_true")
    a = ap.parse_args()
    exp_dir = find_exp(a.exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    D = load_data(ROOT / "data")
    if a.stage == "l1":
        l1_stage(cfg, exp_dir, a.split, D)
    else:
        l2_stage(cfg, exp_dir, a, D)


if __name__ == "__main__":
    main()
