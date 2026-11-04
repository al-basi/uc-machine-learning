"""Run one experiment from experiments/<EXP>/config.yaml.

    python tools/run_exp.py E0001 [--screen] [--holdout] [--no-full] [--seeds 0 1 2]

--screen   only the 2021 fold and the first seed (fast screening, not kept without full CV)
--holdout  also train on dev and score the locked 2022 holdout (log in HOLDOUT_LOG.md)
--no-full  skip the refit on all training cases and the test prediction

Writes metrics.json, env.txt, artifacts/ (oof, test predictions, submission.csv) and updates
experiments/registry.csv. notes.md is written by hand.
"""
import argparse
import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_raw, case_tensors, UNITS, H  # noqa: E402
from src.features import unit_static, build_matrix, FUTURE_VOLUME_GROUPS  # noqa: E402
from src.folds import make_folds  # noqa: E402
from src.train import case_rows, micro_auc, per_unit_auc  # noqa: E402
from src.models import make_model  # noqa: E402

EXP = ROOT / "experiments"
REG_COLS = ["exp_id", "date", "parent_id", "git_commit", "hypothesis", "change", "model_family",
            "uses_future_volume", "cv_2019", "cv_2020", "cv_2021", "cv_mean", "seed_std", "holdout_2022",
            "public_lb", "runtime_min", "hardware", "status", "notes"]
NU = len(UNITS)


def find_exp(exp_id):
    m = sorted(EXP.glob(f"{exp_id}_*"))
    assert len(m) == 1, f"expected one folder for {exp_id}, found {m}"
    return m[0]


def git_hash():
    """Short commit of the code. On IDUN (no git) the commit is written to GIT_COMMIT by tools/idun/sync.sh push."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        f = ROOT / "GIT_COMMIT"
        return f.read_text().strip() if f.exists() else "nogit"


def load_data(data_dir):
    cache = ROOT / "cache" / "tensors.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    raw = load_raw(data_dir)
    tr = case_tensors(raw, raw["train_cases"]["starttime"])
    te = case_tensors(raw, raw["test_cases"]["starttime"])
    allT = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True))
            for k in tr}
    out = {"T": allT, "Y": raw["Y"], "train_cases": raw["train_cases"], "test_cases": raw["test_cases"],
           "sample_cols": raw["sample_cols"], "topology": raw["topology"]}
    cache.parent.mkdir(exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")   # atomic: parallel jobs may build the cache at once
    pd.to_pickle(out, tmp)
    os.replace(tmp, cache)
    return out


def update_registry(row):
    path = EXP / "registry.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["exp_id"] != row["exp_id"]]
    rows.append({k: row.get(k, "") for k in REG_COLS})
    rows.sort(key=lambda r: r["exp_id"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REG_COLS)
        w.writeheader()
        w.writerows(rows)


def hardware():
    host = platform.node()
    if "idun" in host or os.environ.get("SLURM_JOB_ID"):
        return f"IDUN {host} | {os.environ.get('SLURM_CPUS_PER_TASK', '?')} cpus | job {os.environ.get('SLURM_JOB_ID', '?')}"
    return f"local {platform.processor() or host} | {os.cpu_count()} threads"


def register(exp_dir):
    """Build or refresh the registry row of an experiment from its config.yaml and metrics.json."""
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    res = json.loads((exp_dir / "metrics.json").read_text())
    exp_id = cfg["exp_id"]
    years = sorted(int(y) for y in res["folds"])
    uses_future = bool(set(cfg["features"]["groups"]) & FUTURE_VOLUME_GROUPS) or cfg.get("uses_future_volume", False)
    old = {}
    if (EXP / "registry.csv").exists():
        r = pd.read_csv(EXP / "registry.csv", dtype=str).set_index("exp_id")
        if exp_id in r.index:
            old = r.loc[exp_id].fillna("").to_dict()
    update_registry({
        "exp_id": exp_id, "date": res["date"], "parent_id": cfg.get("parent_id") or "",
        "git_commit": res["git_commit"], "hypothesis": cfg.get("hypothesis", ""), "change": cfg.get("change", ""),
        "model_family": cfg["model"]["type"], "uses_future_volume": str(uses_future).lower(),
        **{f"cv_{y}": f"{res['folds'][str(y)]['auc_seed_mean']:.5f}" for y in years},
        "cv_mean": f"{res['cv_mean']:.5f}",
        "seed_std": f"{res['seed_std']:.5f}" if res.get("seed_std") is not None else "",
        "holdout_2022": f"{res['holdout_2022']:.5f}" if "holdout_2022" in res else old.get("holdout_2022", ""),
        "public_lb": old.get("public_lb", ""), "runtime_min": f"{res['runtime_min']:.1f}",
        "hardware": res.get("hardware", ""), "status": old.get("status", "") or "pending", "notes": old.get("notes", ""),
    })


def run_one_fold(a, exp_dir, model, X, yrow, Y, folds, dev_idx, hold_idx, seeds, names, t0):
    """--fold: one CV fold (or the 2022 holdout) with all seeds; writes fold_<year>.json and artifacts/fold_<year>.npz."""
    if a.fold == 2022:
        tr, va = dev_idx, hold_idx
    else:
        tr, va = next((f[0], f[1]) for f in folds if f[2] == a.fold)
    ds = model.dataset(("fold", a.fold), X[case_rows(tr)], yrow[case_rows(tr)], tr)
    preds, out = [], {"year": a.fold, "per_seed": {}}
    for s in seeds:
        p = model.predict(model.fit(ds, s), X[case_rows(va)], va).reshape(len(va), NU * H)
        preds.append(p.astype(np.float32))
        out["per_seed"][str(s)] = micro_auc(Y[va], p)
        print(f"  fold {a.fold} seed {s}: auc={out['per_seed'][str(s)]:.5f} ({time.time() - t0:.0f}s)", flush=True)
    out["auc_seed_avg_pred"] = micro_auc(Y[va], np.mean(preds, 0))
    out.update({"runtime_min": (time.time() - t0) / 60, "hardware": hardware(), "git_commit": git_hash(),
                "n_features": len(names), "features": names, "seeds": seeds})
    tag = "fwd" if a.forward else "fold"
    np.savez_compressed(exp_dir / "artifacts" / f"{tag}_{a.fold}.npz", va=va, pred=np.stack(preds))
    (exp_dir / f"{tag}_{a.fold}.json").write_text(json.dumps(out, indent=1, default=str))


def merge_folds(exp_id):
    """--merge: build metrics.json, oof.parquet, holdout_pred.parquet and the registry row from the --fold outputs."""
    exp_dir = find_exp(exp_id)
    D = load_data(ROOT / "data")
    Y, runs, cols = D["Y"], D["train_cases"]["Run No"].to_numpy(), D["sample_cols"][1:]
    parts = {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in exp_dir.glob("fold_*.json")}
    years = sorted(y for y in parts if y != 2022)
    seeds = parts[years[0]]["seeds"]
    res = {"folds": {}, "per_seed": {}}
    for y in years:
        for s in seeds:
            res["per_seed"][f"{y}_s{s}"] = parts[y]["per_seed"][str(s)]
        res["folds"][str(y)] = {"auc_seed_mean": float(np.mean([parts[y]["per_seed"][str(s)] for s in seeds])),
                                "auc_seed_avg_pred": parts[y]["auc_seed_avg_pred"]}
    seed_cv = [np.mean([res["per_seed"][f"{y}_s{s}"] for y in years]) for s in seeds]
    res["cv_mean"] = float(np.mean(seed_cv))
    res["seed_std"] = float(np.std(seed_cv, ddof=1)) if len(seeds) > 1 else None
    art = exp_dir / "artifacts"
    npz = {y: np.load(art / f"fold_{y}.npz") for y in parts}
    va_all = np.concatenate([npz[y]["va"] for y in years])
    oof = np.concatenate([npz[y]["pred"].mean(0) for y in years])
    res["per_unit_auc"] = per_unit_auc(Y[va_all], oof)
    df = pd.DataFrame(oof, columns=cols)
    df.insert(0, "Run No", runs[va_all])
    df.to_parquet(art / "oof.parquet")
    np.save(art / "oof_seeds.npy", np.concatenate([npz[y]["pred"] for y in years], axis=1).astype(np.float16))
    if 2022 in parts:
        hp, hv = npz[2022]["pred"].mean(0), npz[2022]["va"]
        res["holdout_2022"] = micro_auc(Y[hv], hp)
        res["holdout_per_unit"] = per_unit_auc(Y[hv], hp)
        hdf = pd.DataFrame(hp, columns=cols)
        hdf.insert(0, "Run No", runs[hv])
        hdf.to_parquet(art / "holdout_pred.parquet")
    first = parts[years[0]]
    res.update({"runtime_min": sum(p["runtime_min"] for p in parts.values()), "seeds": seeds, "screen": False,
                "n_features": first["n_features"], "features": first["features"],
                "hardware": first["hardware"] + f" | {len(parts)} parallel fold jobs",
                "git_commit": first["git_commit"], "date": f"{dt.datetime.now():%Y-%m-%d %H:%M}"})
    (exp_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    register(exp_dir)
    if "holdout_2022" in res:
        with open(EXP / "HOLDOUT_LOG.md", "a", encoding="utf-8") as f:
            f.write(f"| {res['date']} | {exp_id} | {res['git_commit']} | cv={res['cv_mean']:.5f} | "
                    f"holdout={res['holdout_2022']:.5f} |\n")
    print(f"{exp_id}: CV {res['cv_mean']:.5f} (std {res['seed_std']}) "
          + " ".join(f"{y}:{res['folds'][str(y)]['auc_seed_mean']:.5f}" for y in years)
          + (f" holdout {res['holdout_2022']:.5f}" if "holdout_2022" in res else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--no-full", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--shuffle-seed", type=int, default=12345, help="seed of the label permutation of --shuffle-labels")
    ap.add_argument("--shuffle-labels", choices=["case", "cell", "all"],
                    help="leakage audit (1 seed, no holdout/full fit). Labels are permuted within each calendar year, "
                         "so no validation-year labels move into training. case: whole 14x168 blocks move between "
                         "cases (unit/hour structure kept, expect about the unit x hour prior); cell: every cell is "
                         "permuted within its year (expect about 0.5, above it when features recognise years with a high ON rate); "
                         "all: every cell is permuted over all years, which removes the ON rate per year as well")
    ap.add_argument("--holdout-only", action="store_true",
                    help="skip CV; train on dev, score the 2022 holdout and add it to metrics.json")
    ap.add_argument("--after-cv", action="store_true",
                    help="skip CV (metrics.json exists); run --holdout if given and the full fit unless --no-full")
    ap.add_argument("--register-only", action="store_true",
                    help="only (re)build the registry row from metrics.json, e.g. after pulling from IDUN")
    ap.add_argument("--fold", type=int, choices=[2019, 2020, 2021, 2022],
                    help="run one CV fold (2022 = train on dev, score the holdout) as its own job; then --merge")
    ap.add_argument("--forward", action="store_true",
                    help="with --fold: train only on the years before the fold; writes fwd_<year>.json and artifacts/fwd_<year>.npz")
    ap.add_argument("--merge", action="store_true",
                    help="combine the --fold outputs into metrics.json, oof.parquet and the registry row")
    ap.add_argument("--threads", type=int, help="override num_threads in the model params")
    a = ap.parse_args()
    if a.merge:
        merge_folds(a.exp_id)
        return
    if a.register_only:
        exp_dir = find_exp(a.exp_id)
        register(exp_dir)
        res = json.loads((exp_dir / "metrics.json").read_text())
        log = EXP / "HOLDOUT_LOG.md"
        if "holdout_2022" in res and f"| {a.exp_id} |" not in log.read_text(encoding="utf-8"):
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"| {res['date']} | {a.exp_id} | {res['git_commit']} | cv={res['cv_mean']:.5f} | "
                        f"holdout={res['holdout_2022']:.5f} |\n")
        return

    t0 = time.time()
    exp_dir = find_exp(a.exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    seeds = a.seeds if a.seeds else cfg.get("seeds", [0, 1, 2])
    if a.screen or a.shuffle_labels:
        seeds = seeds[:1]
    art = exp_dir / "artifacts"
    art.mkdir(exist_ok=True)

    D = load_data(ROOT / "data")
    T, Y = D["T"], D["Y"]
    n_tr = len(D["train_cases"])
    S = unit_static(D["topology"])
    t1 = time.time()
    X, names = build_matrix(T, S, cfg["features"]["groups"], cfg["features"].get("params", {}))
    drop = cfg["features"].get("drop", [])
    if drop:
        keep = [i for i, nm in enumerate(names) if nm not in drop]
        X, names = X[:, keep], [names[i] for i in keep]
    print(f"features: {len(names)} cols, {X.shape[0]} rows, built in {time.time() - t1:.0f}s", flush=True)
    yrow = Y.reshape(-1).astype(np.float32)
    if a.shuffle_labels:
        rng = np.random.default_rng(a.shuffle_seed)
        yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
        Ys = rng.permutation(Y.reshape(-1)).reshape(Y.shape) if a.shuffle_labels == "all" else Y.copy()
        for y_ in (np.unique(yr) if a.shuffle_labels != "all" else []):
            idx = np.flatnonzero(yr == y_)
            if a.shuffle_labels == "case":
                Ys[idx] = Y[rng.permutation(idx)]
            else:
                Ys[idx] = rng.permutation(Y[idx].reshape(-1)).reshape(Y[idx].shape)
        yrow = Ys.reshape(-1).astype(np.float32)  # scoring below uses the true Y

    starts = D["train_cases"]["starttime"]
    dev_idx, hold_idx, folds = make_folds(starts)
    # optional: leave whole years out of every training set (validation sets are unchanged)
    excl = cfg.get("train_exclude_years", [])
    keep_tr = ~np.isin(pd.DatetimeIndex(starts).year.to_numpy(), excl)
    if excl:
        folds = [(tr[keep_tr[tr]], va, y) for tr, va, y in folds]
        dev_idx = dev_idx[keep_tr[dev_idx]]
    if a.screen:
        folds = [f for f in folds if f[2] == 2021]
    if a.forward:
        yrs = pd.DatetimeIndex(starts).year.to_numpy()
        folds = [(tr[yrs[tr] < y], va, y) for tr, va, y in folds]

    if a.threads:
        cfg["model"].setdefault("params", {})["num_threads"] = a.threads
    model = make_model(cfg["model"], names)
    alpha = cfg["model"].get("calc_time_weight")
    if alpha:  # case weight (t / median t) ** -alpha, t = SHOP's run time (training cases only, never a feature)
        t = pd.read_csv(ROOT / "data/kernel/Unit_commitment_decisions.csv",
                        usecols=["total_calculation_time"])["total_calculation_time"].to_numpy(float)
        model.case_w = np.clip((t / np.median(t)) ** -float(alpha), 0.2, 5.0)
    if a.fold:
        run_one_fold(a, exp_dir, model, X, yrow, Y, folds, dev_idx, hold_idx, seeds, names, t0)
        return
    if a.holdout_only or a.after_cv:
        res = json.loads((exp_dir / "metrics.json").read_text())
        folds = []
        if a.holdout_only:
            a.holdout, a.no_full = True, True
    else:
        res = {"folds": {}, "per_seed": {}}
    oof = {s: np.full((n_tr, NU * H), np.nan, np.float32) for s in seeds}
    for tr, va, year in folds:
        tf = time.time()
        ds = model.dataset(("fold", year), X[case_rows(tr)], yrow[case_rows(tr)], tr)
        for s in seeds:
            m = model.fit(ds, s)
            oof[s][va] = model.predict(m, X[case_rows(va)], va).reshape(len(va), NU * H)
            res["per_seed"][f"{year}_s{s}"] = micro_auc(Y[va], oof[s][va])
            print(f"  fold {year} seed {s}: auc={res['per_seed'][f'{year}_s{s}']:.5f} "
                  f"({time.time() - tf:.0f}s)", flush=True)
        avg = np.mean([oof[s][va] for s in seeds], 0)
        res["folds"][year] = {
            "auc_seed_mean": float(np.mean([res["per_seed"][f"{year}_s{s}"] for s in seeds])),
            "auc_seed_avg_pred": micro_auc(Y[va], avg),
        }
    if not (a.holdout_only or a.after_cv):
        years = [f[2] for f in folds]
        seed_cv = [np.mean([res["per_seed"][f"{y}_s{s}"] for y in years]) for s in seeds]
        res["cv_mean"] = float(np.mean(seed_cv))
        res["seed_std"] = float(np.std(seed_cv, ddof=1)) if len(seeds) > 1 else None
        va_all = np.concatenate([f[1] for f in folds])
        oof_avg = np.mean([oof[s] for s in seeds], 0)
        res["per_unit_auc"] = per_unit_auc(Y[va_all], oof_avg[va_all])
        print(f"CV mean {res['cv_mean']:.5f} seed_std {res['seed_std']} folds "
              + " ".join(f"{y}:{res['folds'][y]['auc_seed_mean']:.5f}" for y in years), flush=True)
        oof_df = pd.DataFrame(oof_avg[va_all], columns=D["sample_cols"][1:])
        oof_df.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[va_all])
        if a.shuffle_labels:
            res.update({"shuffle_labels": a.shuffle_labels, "git_commit": git_hash(), "runtime_min": (time.time() - t0) / 60})
            perm = "" if a.shuffle_seed == 12345 else f"_p{a.shuffle_seed}"
            (exp_dir / f"metrics_shuffle_{a.shuffle_labels}{perm}.json").write_text(json.dumps(res, indent=1, default=str))
            print("label shuffle test written", flush=True)
            return
        oof_df.to_parquet(art / ("oof_screen.parquet" if a.screen else "oof.parquet"))
        if not a.screen:
            np.save(art / "oof_seeds.npy", np.stack([oof[s][va_all] for s in seeds]).astype(np.float16))

    if a.holdout:
        ds = model.dataset(("dev",), X[case_rows(dev_idx)], yrow[case_rows(dev_idx)], dev_idx)
        hp = np.mean([model.predict(model.fit(ds, s), X[case_rows(hold_idx)], hold_idx) for s in seeds], 0)
        hp = hp.reshape(len(hold_idx), NU * H)
        res["holdout_2022"] = micro_auc(Y[hold_idx], hp)
        res["holdout_per_unit"] = per_unit_auc(Y[hold_idx], hp)
        print(f"HOLDOUT 2022: {res['holdout_2022']:.5f}", flush=True)
        hdf = pd.DataFrame(hp, columns=D["sample_cols"][1:])
        hdf.insert(0, "Run No", D["train_cases"]["Run No"].to_numpy()[hold_idx])
        hdf.to_parquet(art / "holdout_pred.parquet")
        with open(EXP / "HOLDOUT_LOG.md", "a", encoding="utf-8") as f:
            f.write(f"| {dt.datetime.now():%Y-%m-%d %H:%M} | {a.exp_id} | {git_hash()} | "
                    f"cv={res['cv_mean']:.5f} | holdout={res['holdout_2022']:.5f} |\n")

    if not a.no_full and not a.screen:
        all_idx = np.flatnonzero(keep_tr)
        te_idx = np.arange(n_tr, n_tr + len(D["test_cases"]))
        ds = model.dataset(("all",), X[case_rows(all_idx)], yrow[case_rows(all_idx)], all_idx)
        tp = np.mean([model.predict(model.fit(ds, s), X[case_rows(te_idx)], te_idx) for s in seeds], 0)
        tp = np.clip(tp.reshape(len(te_idx), NU * H), 0, 1)
        sub = pd.DataFrame(tp, columns=D["sample_cols"][1:])
        sub.insert(0, "Run No", D["test_cases"]["Run No"].to_numpy())
        sub.to_parquet(art / "test_pred.parquet")
        sub.to_csv(art / "submission.csv", index=False, float_format="%.6f")
        print("wrote submission", sub.shape, flush=True)

    runtime = (time.time() - t0) / 60
    if a.holdout_only or a.after_cv:
        res.update({"holdout_runtime_min": runtime, "holdout_git_commit": git_hash(), "holdout_hardware": hardware()})
        (exp_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
        register(exp_dir)
        print(f"done in {runtime:.1f} min", flush=True)
        return
    res.update({"runtime_min": runtime, "seeds": seeds, "screen": a.screen, "n_features": len(names),
                "features": names, "hardware": hardware(),
                "git_commit": git_hash(), "date": f"{dt.datetime.now():%Y-%m-%d %H:%M}"})
    name = "metrics_screen.json" if a.screen else "metrics.json"
    (exp_dir / name).write_text(json.dumps(res, indent=1, default=str))
    (exp_dir / "env.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True,
                                                    text=True).stdout)
    if not a.screen:
        register(exp_dir)
    print(f"done in {runtime:.1f} min", flush=True)


if __name__ == "__main__":
    main()
