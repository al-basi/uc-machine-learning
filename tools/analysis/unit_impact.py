"""AUC gain per unit if only that unit's weekly level were right, and how good the physics models are alone."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS
from src.train import micro_auc
from tools.blend import logit, load
from tools.run_exp import load_data

D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8)
n, U, H = Y.shape
runs = D["train_cases"]["Run No"].to_numpy()
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
oof = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/oof.parquet")["Run No"].to_numpy()
hold = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/holdout_pred.parquet")["Run No"].to_numpy()
idx = {r: i for i, r in enumerate(runs)}
L = np.full(Y.shape, np.nan)
for name, rr in (("oof.parquet", oof), ("holdout_pred.parquet", hold)):
    L[[idx[r] for r in rr]] = (0.5 * logit(load("E0140", name, rr)) + 0.5 * logit(load("E0141", name, rr))).reshape(len(rr), U, H)
P = 1 / (1 + np.exp(-L))
rows = []
for y in (2019, 2020, 2021, 2022):
    m = (yr == y) & ~np.isnan(L[:, 0, 0])
    T, Lm, Pm = Y[m], L[m], P[m]
    base = micro_auc(T, Lm)
    q = np.clip(T.mean(2, keepdims=True), 1 / 336, 1 - 1 / 336)
    qh = np.clip(Pm.mean(2, keepdims=True), 1 / 336, 1 - 1 / 336)
    shift = np.log(q / (1 - q)) - np.log(qh / (1 - qh))
    row = dict(year=y, base=base)
    for u in range(U):
        Lu = Lm.copy()
        Lu[:, u] += shift[:, u]
        row[UNITS[u]] = micro_auc(T, Lu) - base
    rows.append(row)
df = pd.DataFrame(rows).set_index("year")
print((df * 1e4).round(1).T.assign(mean=lambda d: d.mean(1).round(1)).sort_values("mean", ascending=False).to_string())
print("\non-share per unit by year")
print(pd.DataFrame({y: Y[yr == y].mean((0, 2)) for y in sorted(set(yr))}, index=UNITS).round(3).to_string())
for f, keys in (("cache/milp_v1.npz", None), ("cache/lpm_v1.npz", None)):
    p = ROOT / f
    if not p.exists():
        print("missing", f); continue
    z = np.load(p)
    print(f, {k: z[k].shape for k in z.files})
    a = z[z.files[0]][:n]
    for y in (2019, 2020, 2021, 2022):
        m = yr == y
        ok = ~np.isnan(a[m]).any((1, 2))
        print("  ", y, "standalone micro AUC", round(micro_auc(Y[m][ok], a[m][ok]), 4), "per unit",
              np.round([micro_auc(Y[m][ok][:, u:u + 1], a[m][ok][:, u:u + 1]) for u in range(U)], 3).tolist(),
              "level rmse", np.round(np.sqrt(((a[m][ok].mean(2) - Y[m][ok].mean(2)) ** 2).mean(0)), 3).tolist() if f.endswith("milp_v1.npz") else "", flush=True)
