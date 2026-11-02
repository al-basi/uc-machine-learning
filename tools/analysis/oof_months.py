"""Where a model loses AUC within a dev year: AUC and level error per month and unit, with the drivers next to them.

    python tools/analysis/oof_months.py E0214 2020
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data import UNITS, RES
from tools.run_exp import load_data, find_exp

exp, year = sys.argv[1], int(sys.argv[2])
D = load_data(ROOT / "data")
Y, T = D["Y"].astype(np.int8), D["T"]
n = len(Y)
start = pd.DatetimeIndex(D["train_cases"]["starttime"])
z = np.load(find_exp(exp) / "artifacts" / f"fold_{year}.npz")
va, p = z["va"], z["pred"].mean(0).reshape(-1, 14, 168)
y = Y[va]
print("year AUC", round(roc_auc_score(y.ravel(), p.ravel()), 5), "ON share", round(y.mean(), 3))
L = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ym = start[va].strftime("%Y-%m").to_numpy()
PP = T["P"][va].astype(float); WV = T["WV"][va, 7]; VOL = T["VOL"][va, 0]; INF = T["INF"][va]
mx = np.array([float(D["topology"]["model"]["reservoir"][r]["max_vol"]) for r in RES])
base = roc_auc_score(y.ravel(), L.ravel())
rows = []
for m in np.unique(ym):
    k = ym == m
    # loss of the global AUC if this month's rows were scored perfectly: how much AUC the month costs
    Lp = L.copy()
    Lp[k] = np.where(y[k] == 1, 50.0, -50.0)
    rows.append(dict(month=m, cases=int(k.sum()), auc=roc_auc_score(y[k].ravel(), L[k].ravel()), cost=roc_auc_score(y.ravel(), Lp.ravel()) - base,
                     on=y[k].mean(), lvl_rmse=np.sqrt(((p[k].mean(2) - y[k].mean(2)) ** 2).mean()), P=PP[k].mean(), Pstd=PP[k].std(1).mean(),
                     wv=WV[k].mean(), fill=(VOL[k] / mx).mean(), inflow=INF[k].sum(2).mean()))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nAUC cost per unit if scored perfectly, and AUC within unit")
for u, g in enumerate(UNITS):
    Lp = L.copy()
    Lp[:, u] = np.where(y[:, u] == 1, 50.0, -50.0)
    print(f"{g:15s} cost {roc_auc_score(y.ravel(), Lp.ravel()) - base:.5f} auc {roc_auc_score(y[:, u].ravel(), L[:, u].ravel()):.4f} on {y[:, u].mean():.3f} lvl {np.sqrt(((p[:, u].mean(1) - y[:, u].mean(1)) ** 2).mean()):.3f}")
