"""Is the state at the start of a case carried over from the case of the day before? Agreement of the labels on the hours
two daily cases share, and how well the MILP of the case before predicts the first hours of a case compared to the MILP
of the case itself. Years up to 2021 only.

    python tools/analysis/state_carry.py milpl
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data import UNITS
from tools.run_exp import load_data

tag = sys.argv[1] if len(sys.argv) > 1 else "milpl"
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8)
n, U, H = Y.shape
start = pd.DatetimeIndex(D["train_cases"]["starttime"])
z = np.load(ROOT / "cache" / f"{tag}_v1.npz")
u = np.nan_to_num(z["u"][:n], nan=0.0)
day = (start[1:] - start[:-1]) == pd.Timedelta("1D")
keep = np.flatnonzero(day & (start[1:].year <= 2021)) + 1     # case i whose case i-1 started the day before
print("consecutive cases", len(keep), "of", n)

ov = lambda A, B: (A[keep][:, :, :144] == B[keep - 1][:, :, 24:]).mean((0, 2))
print("\nlabels: same hour in case i and in case i-1, per unit, on the 144 shared hours")
print(" ".join(f"{a:.3f}" for a in ov(Y, Y)), "| mean", round(ov(Y, Y).mean(), 4))
print("\nfirst hour of case i given hour 24 of case i-1 (the same clock hour) vs hour 23 (the hour before)")
for u_, g in enumerate(UNITS):
    y0 = Y[keep, u_, 0]
    a = (y0 == Y[keep - 1, u_, 24]).mean()
    b = (y0 == Y[keep - 1, u_, 23]).mean()
    c = (y0 == u[keep, u_, 0]).mean()
    d = (y0 == u[keep - 1, u_, 24]).mean()
    print(f"{g:15s} label(i-1,24) {a:.3f} label(i-1,23) {b:.3f} | milp(i,0) {c:.3f} milp(i-1,24) {d:.3f} | on {y0.mean():.3f}")

print("\nhow far into the case the labels of case i-1 help: agreement by hour of case i")
for h in (0, 1, 3, 6, 12, 24, 48, 96, 143):
    print(f"  h{h:3d} label(i-1) {(Y[keep, :, h] == Y[keep - 1, :, h + 24]).mean():.3f} milp(i) {(Y[keep, :, h] == u[keep, :, h]).mean():.3f} "
          f"milp(i-1) {(Y[keep, :, h] == u[keep - 1, :, h + 24]).mean():.3f} milp same {(u[keep, :, h] == u[keep - 1, :, h + 24]).mean():.3f}")

print("\nwhen the two MILPs disagree on the same clock hour, who is right?")
d = u[keep][:, :, :144] != u[keep - 1][:, :, 24:]
yy = Y[keep][:, :, :144]
print(f"  disagree on {d.mean():.3f} of the cells; own MILP right {(u[keep][:, :, :144][d] == yy[d]).mean():.3f}")
print("  AUC of adding the previous MILP to the own one (own x 2 + previous):",
      round(roc_auc_score(yy.ravel(), (2 * u[keep][:, :, :144] + u[keep - 1][:, :, 24:]).ravel()), 4),
      "own only:", round(roc_auc_score(yy.ravel(), u[keep][:, :, :144].ravel()), 4))
