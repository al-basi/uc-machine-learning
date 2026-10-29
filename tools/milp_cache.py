"""Solve the full-system MILP (src/shop_milp.py) for every train and test case and write cache/milp_v1.npz.

    python tools/milp_cache.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from run_exp import load_data  # noqa: E402
from src.features import unit_static, milp_schedule  # noqa: E402
import numpy as np  # noqa: E402

D = load_data(ROOT / "data")
unit_static(D["topology"])
t = time.time()
u, pf = milp_schedule(D["T"])
z = np.load(ROOT / "cache/milp_v1.npz")
print(f"{len(u)} cases in {(time.time() - t) / 60:.1f} min, status counts {np.bincount(z['status'].astype(int))}, "
      f"nan cases {int(np.isnan(u).any((1, 2)).sum())}, on rate {np.nanmean(u):.3f}", flush=True)
n = len(D["train_cases"])
Y = D["Y"]
from sklearn.metrics import roc_auc_score  # noqa: E402
ok = ~np.isnan(pf[:n]).any((1, 2))
print("train agree", float((u[:n][ok] == Y[ok]).mean()), "AUC pf", roc_auc_score(Y[ok].ravel(), pf[:n][ok].ravel()))
