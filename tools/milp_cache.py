"""Solve the full-system MILP and its LP relaxation (src/shop_milp.py) for every train and test case and write
cache/milp_v1.npz and cache/lpm_v1.npz.

    python tools/milp_cache.py [milp] [lpm] [lpsys] [lpmf]
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from run_exp import load_data  # noqa: E402
from src.features import unit_static, milp_schedule, lp_margin, lp_shadows, lp_margin_fixed  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

D = load_data(ROOT / "data")
unit_static(D["topology"])
n, Y = len(D["train_cases"]), D["Y"]
which = sys.argv[1:] or ["milp", "lpm"]
for w in which:
    t = time.time()
    if w == "lpmf":
        m = lp_margin_fixed(D["T"])
        ok = ~np.isnan(m[:n]).any((1, 2))
        print(f"lpmf: {len(m)} cases in {(time.time() - t) / 60:.1f} min, nan cases {int((~ok).sum())}, train AUC "
              f"{roc_auc_score(Y[ok].ravel(), m[:n][ok].ravel()):.4f}", flush=True)
        continue
    if w == "lpsys":
        sh = lp_shadows(D["T"])
        print(f"lpsys: {sh.shape} in {(time.time() - t) / 60:.1f} min, nan {np.isnan(sh).mean():.4f}", flush=True)
        continue
    a, pf = (milp_schedule if w == "milp" else lp_margin)(D["T"])
    ok = ~np.isnan(a[:n]).any((1, 2))
    print(f"{w}: {len(a)} cases in {(time.time() - t) / 60:.1f} min, nan cases {int(np.isnan(a).any((1, 2)).sum())}, "
          f"train AUC {roc_auc_score(Y[ok].ravel(), a[:n][ok].ravel()):.4f}, pf AUC "
          f"{roc_auc_score(Y[ok].ravel(), pf[:n][ok].ravel()):.4f}", flush=True)
