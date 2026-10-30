"""Save a row sample of one experiment's feature matrix for the report (feature list, correlations, single-feature AUC).

    python tools/feature_sample.py E0140 [--rows 200000]

Writes experiments/<EXP>/interpret/feature_sample.parquet (features + label + year + unit, float32) and
feature_groups.csv (feature name -> group).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import UNITS, H  # noqa: E402
from src.features import unit_static, build_matrix, GROUPS  # noqa: E402
from src.train import case_rows  # noqa: E402
from tools.run_exp import load_data, find_exp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--rows", type=int, default=200000)
    a = ap.parse_args()
    exp_dir = find_exp(a.exp_id)
    out = exp_dir / "interpret"
    out.mkdir(exist_ok=True)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    D = load_data(ROOT / "data")
    S = unit_static(D["topology"])
    groups = cfg["features"]["groups"]
    X, names = build_matrix(D["T"], S, groups, cfg["features"].get("params", {}))
    T_small = {k: (v[:2] if hasattr(v, "__len__") and len(v) == len(D["T"]["P"]) else v) for k, v in D["T"].items()}
    group_of = {nm: g for g in groups for nm, _ in GROUPS[g](T_small, S)}
    pd.Series({nm: group_of.get(nm, "base") for nm in names}, name="group").rename_axis("feature").to_csv(
        out / "feature_groups.csv")

    n_tr = len(D["Y"])
    rows = case_rows(np.arange(n_tr))
    rows = np.sort(np.random.default_rng(0).choice(rows, min(a.rows, len(rows)), replace=False))
    df = pd.DataFrame(X[rows], columns=names).astype(np.float32)
    df["y"] = D["Y"].reshape(-1)[rows].astype(np.int8)
    df["year"] = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()[rows // (len(UNITS) * H)]
    df["unit"] = np.array(UNITS)[(rows // H) % len(UNITS)]
    df.to_parquet(out / "feature_sample.parquet")
    print(f"{len(names)} features, {len(df)} rows -> {out / 'feature_sample.parquet'}")


if __name__ == "__main__":
    main()
