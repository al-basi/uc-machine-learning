"""Standalone quality of the MILP schedule for objective variants, on a sample of the dev period (2022 kept out).

    python tools/analysis/milp_variants.py [every_nth]
"""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS
from src.shop_milp import solve_cases
from src.train import micro_auc
from tools.run_exp import load_data

step = int(sys.argv[1]) if len(sys.argv) > 1 else 20
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); T = D["T"]; n = len(Y)
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
idx = np.flatnonzero(yr <= 2021)[::step]
print("cases", len(idx), flush=True)
VARIANTS = {"loss": dict(dump="value", loss=True), "loss+tunnel": dict(dump="value", loss="tunnel"),
            "loss+pq": dict(dump="value", loss=True, pq=True), "tunnel+pq": dict(dump="value", loss="tunnel", pq=True)}
for name, kw in VARIANTS.items():
    t0 = time.time()
    u, pf, st = solve_cases(D["topology"], T, idx, **kw)
    m, _, _ = solve_cases(D["topology"], T, idx, lp=True, **kw)
    print(f"== MILP {name}: {time.time() - t0:.0f} s, status {np.unique(st, return_counts=True)}", flush=True)
    u = np.nan_to_num(u, nan=0.0); m = np.nan_to_num(m, nan=-1e3)
    for lo, hi in ((2015, 2018), (2019, 2021)):
        k = (yr[idx] >= lo) & (yr[idx] <= hi)
        yy, uu, mm = Y[idx][k], u[k], m[k]
        comb = uu * 1000 + np.clip(mm, -500, 500)
        pu = [micro_auc(yy[:, g:g + 1], comb[:, g:g + 1]) for g in range(len(UNITS))]
        print(f"  {lo}-{hi} acc {(uu == yy).mean():.3f} lvl {np.sqrt(((uu.mean(2) - yy.mean(2)) ** 2).mean(0)).mean():.3f} AUC u {micro_auc(yy, uu):.4f} u+lp {micro_auc(yy, comb):.4f} | "
              + " ".join(f"{p:.3f}" for p in pu), flush=True)
        print("     acc per unit " + " ".join(f"{a:.3f}" for a in (uu == yy).mean((0, 2))), flush=True)
        print("     false on     " + " ".join(f"{a:.3f}" for a in ((uu == 1) & (yy == 0)).mean((0, 2))), flush=True)
        print("     false off    " + " ".join(f"{a:.3f}" for a in ((uu == 0) & (yy == 1)).mean((0, 2))), flush=True)
