"""Weekly ON share per unit: truth vs E0147, next to the inputs that should explain it.

    python tools/analysis/level_plots.py out.png Lio_G1:2022 Haukeli_G1:2020 Vinje_G3:2020 Kjela_G1:2019
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import UNITS, RES, INTAKE, OUTLET, plant_of
from tools.blend import logit, load
from tools.run_exp import load_data

D = load_data(ROOT / "data")
Y = D["Y"]
T = D["T"]
runs = D["train_cases"]["Run No"].to_numpy()
st = pd.DatetimeIndex(D["train_cases"]["starttime"])
oof = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/oof.parquet")["Run No"].to_numpy()
hold = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/holdout_pred.parquet")["Run No"].to_numpy()
idx = {r: i for i, r in enumerate(runs)}
P = np.full(Y.shape, np.nan)
for name, rr in (("oof.parquet", oof), ("holdout_pred.parquet", hold)):
    L = 0.5 * logit(load("E0140", name, rr)) + 0.5 * logit(load("E0141", name, rr))
    P[[idx[r] for r in rr]] = (1 / (1 + np.exp(-L))).reshape(len(rr), 14, 168)
specs = [s.split(":") for s in sys.argv[2:]]
fig, ax = plt.subplots(len(specs), 1, figsize=(14, 3.6 * len(specs)), squeeze=False)
for a, (u, y) in zip(ax[:, 0], specs):
    j = UNITS.index(u)
    m = st.year == int(y)
    pl = plant_of(u)
    ri = RES.index(INTAKE[pl])
    a.plot(st[m], Y[m, j].mean(1), "k", label="true share", lw=1.3)
    a.plot(st[m], P[m, j].mean(1), "r", label="pred share", lw=1.0)
    b = a.twinx()
    b.plot(st[m], T["P"][:len(Y)][m].mean(1), "g", lw=.7, label="mean price")
    b.plot(st[m], T["WV"][:len(Y), 7, ri][m], "b", lw=.7, label=f"wv end {INTAKE[pl]}")
    if OUTLET[pl]:
        ro = RES.index(OUTLET[pl])
        b.plot(st[m], T["WV"][:len(Y), 7, ro][m], "c", lw=.7, label=f"wv end {OUTLET[pl]}")
    a.set_title(f"{u} {y}: intake {INTAKE[pl]}, outlet {OUTLET[pl]}")
    a.legend(loc="upper left", fontsize=7); b.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig(sys.argv[1], dpi=75)
# day to day behaviour of truth vs prediction
for u, y in specs:
    j = UNITS.index(u); m = st.year == int(y)
    t, p = Y[m, j].mean(1), P[m, j].mean(1)
    print(u, y, "std d(true)", round(np.diff(t).std(), 3), "std d(pred)", round(np.diff(p).std(), 3),
          "corr", round(np.corrcoef(np.diff(t), np.diff(p))[0, 1], 2), "level corr", round(np.corrcoef(t, p)[0, 1], 3))
