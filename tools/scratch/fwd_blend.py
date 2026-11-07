"""Forward-test AUC of a plain logit average of members, from their artifacts/fwd_<year>.npz (run_exp.py --forward).

    python tools/scratch/fwd_blend.py E0294 E0297

Each member's seeds are averaged as probabilities first, as in its oof and in the notebooks.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data import load_raw  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


members = sys.argv[1:]
dirs = [next((ROOT / "experiments").glob(f"{m}_*")) for m in members]
Y = load_raw(ROOT / "data")["Y"]
for year in (2019, 2020):
    zs = [np.load(d / "artifacts" / f"fwd_{year}.npz") for d in dirs]
    va = zs[0]["va"]
    assert all((z["va"] == va).all() for z in zs)
    blend = np.mean([logit(z["pred"].mean(0)) for z in zs], 0)
    print(year, " ".join(f"{m} {roc_auc_score(Y[va].ravel(), z['pred'].mean(0).ravel()):.5f}" for m, z in zip(members, zs)),
          f"blend {roc_auc_score(Y[va].ravel(), blend.ravel()):.5f}", flush=True)
