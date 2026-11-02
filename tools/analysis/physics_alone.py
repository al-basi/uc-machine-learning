"""Standalone quality of the LP / MILP schedule: micro AUC, per unit AUC, weekly level RMSE, against labels."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS
from src.train import micro_auc
from tools.run_exp import load_data
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8)
n, U, H = Y.shape
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
zl = np.load(ROOT / "cache/lpm_v1.npz"); zm = np.load(ROOT / "cache/milp_v1.npz")
print("milp keys", {k: zm[k].shape for k in zm.files}, "status", np.unique(zm["status"], return_counts=True))
S = {"LP margin": zl["m"][:n], "LP power frac": zl["pf"][:n]}
for k in zm.files:
    if zm[k].ndim == 3:
        S["MILP " + k] = zm[k][:n]
for name, a in S.items():
    a = np.nan_to_num(a, nan=-1e3)
    print("==", name)
    for y in (2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022):
        m = yr == y
        pu = [micro_auc(Y[m][:, u:u + 1], a[m][:, u:u + 1]) for u in range(U)]
        msg = f"  {y} micro {micro_auc(Y[m], a[m]):.4f} per-unit " + " ".join(f"{p:.3f}" for p in pu)
        if name.startswith("MILP u") or name.startswith("LP power"):
            on = (a[m] > (0.5 if name.startswith("MILP u") else 1e-3))
            msg += f" | acc {(on == Y[m]).mean():.3f} level rmse {np.sqrt(((on.mean(2) - Y[m].mean(2)) ** 2).mean(0)).mean():.3f}"
        print(msg, flush=True)
print("units", UNITS)
