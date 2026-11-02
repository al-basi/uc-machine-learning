"""Standalone per-unit AUC of the LP effective margin for objective variants, on a sample of the dev period.
2022 is kept out: the variant is chosen here, the holdout only judges the final model.

    python tools/analysis/lp_variants.py [every_nth]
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

step = int(sys.argv[1]) if len(sys.argv) > 1 else 5
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); T = D["T"]; n = len(Y)
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
idx = np.flatnonzero(yr <= 2021)[::step]
print("cases", len(idx), flush=True)
VARIANTS = {"free (current)": dict(dump="free"), "dump=value": dict(dump="value")}
res = {}
for name, kw in VARIANTS.items():
    t0 = time.time()
    m, pf, st = solve_cases(D["topology"], T, idx, lp=True, **kw)
    res[name] = (m, pf)
    print(f"== {name}: {time.time() - t0:.0f} s, status {np.unique(st, return_counts=True)}", flush=True)
    for lo, hi in ((2015, 2018), (2019, 2019), (2020, 2020), (2021, 2021)):
        k = (yr[idx] >= lo) & (yr[idx] <= hi)
        yy, mm, pp = Y[idx][k], np.nan_to_num(m[k], nan=-1e3), pf[k]
        pu = [micro_auc(yy[:, u:u + 1], mm[:, u:u + 1]) for u in range(len(UNITS))]
        on = pp > 1e-3
        print(f"  {lo}-{hi} micro {micro_auc(yy, mm):.4f} mean-unit {np.mean(pu):.4f} acc {(on == yy).mean():.3f} lvl {np.sqrt(((on.mean(2) - yy.mean(2)) ** 2).mean(0)).mean():.3f} | "
              + " ".join(f"{p:.3f}" for p in pu), flush=True)
print("units", UNITS)
