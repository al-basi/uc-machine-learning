"""Where does the AUC loss of the best tree blend (E0147) sit? Oracles on dev years and the 2022 holdout.

    python tools/analysis/error_budget.py
"""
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
starts = pd.DatetimeIndex(D["train_cases"]["starttime"])
yr = starts.year.to_numpy()
oof = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/oof.parquet")["Run No"].to_numpy()
hold = pd.read_parquet(ROOT / "experiments/E0140_lgbm103_lpm/artifacts/holdout_pred.parquet")["Run No"].to_numpy()
idx_of = {r: i for i, r in enumerate(runs)}


def get(name, rr):
    return 0.5 * logit(load("E0140", name, rr)) + 0.5 * logit(load("E0141", name, rr))


sets = {}
Loof = get("oof.parquet", oof).reshape(-1, U, H)
ioof = np.array([idx_of[r] for r in oof])
for y in (2019, 2020, 2021):
    m = yr[ioof] == y
    sets[y] = (ioof[m], Loof[m])
Lh = get("holdout_pred.parquet", hold).reshape(-1, U, H)
sets[2022] = (np.array([idx_of[r] for r in hold]), Lh)

rows = []
for y, (ii, L) in sets.items():
    T = Y[ii]
    base = micro_auc(T, L)
    P = 1 / (1 + np.exp(-L))
    # oracle A: true weekly ON count per (case, unit) + the model's hour order
    R = L.argsort(2).argsort(2)                       # hour rank inside (case, unit), 0..167
    k = T.sum(2, keepdims=True)
    A = (R >= H - k).astype(np.float32) + 1e-3 * (R / H) + 1e-3 * P
    # oracle B: the model's weekly level + the true hours first (timing perfect, level from the model)
    khat = np.rint(P.sum(2, keepdims=True)).astype(int)
    Rt = (T + 1e-3 * np.random.default_rng(0).random(T.shape)).argsort(2).argsort(2)
    B = (Rt >= H - khat).astype(np.float32) + 1e-3 * (Rt / H)
    # oracle C: true weekly share as a shift of the logit, model timing kept
    q = np.clip(T.mean(2, keepdims=True), 1 / 336, 1 - 1 / 336)
    qhat = np.clip(P.mean(2, keepdims=True), 1 / 336, 1 - 1 / 336)
    C = L + np.log(q / (1 - q)) - np.log(qhat / (1 - qhat))
    # oracle D: only the case-level system bias fixed (one shift per case)
    qs = np.clip(T.mean((1, 2), keepdims=True), 1 / 336, 1 - 1 / 336)
    qhats = np.clip(P.mean((1, 2), keepdims=True), 1 / 336, 1 - 1 / 336)
    Dd = L + np.log(qs / (1 - qs)) - np.log(qhats / (1 - qhats))
    per_unit = [micro_auc(T[:, u:u + 1], L[:, u:u + 1]) for u in range(U)]
    rows.append(dict(year=y, cases=len(ii), auc=base, level_oracle=micro_auc(T, A), level_shift_oracle=micro_auc(T, C),
                     case_shift_oracle=micro_auc(T, Dd), timing_oracle=micro_auc(T, B), mean_unit_auc=np.mean(per_unit)))
    print(y, "per unit", {UNITS[u]: round(per_unit[u], 4) for u in range(U)}, flush=True)
    # level residual: bias, RMSE and day-to-day autocorrelation per unit
    res = (P.mean(2) - T.mean(2))
    ac = [np.corrcoef(res[:-1, u], res[1:, u])[0, 1] for u in range(U)]
    ac7 = [np.corrcoef(res[:-7, u], res[7:, u])[0, 1] for u in range(U)]
    print("   level bias", np.round(res.mean(0), 3).tolist(), "\n   level rmse", np.round(np.sqrt((res ** 2).mean(0)), 3).tolist(),
          "\n   resid autocorr lag1", np.round(ac, 2).tolist(), "lag7", np.round(ac7, 2).tolist(), flush=True)
    # AUC by horizon hour: within-hour AUC (hour position effect)
    prof = [micro_auc(T[:, :, h:h + 24], L[:, :, h:h + 24]) for h in range(0, H, 24)]
    print("   AUC by day of horizon", np.round(prof, 4).tolist(), flush=True)
print(pd.DataFrame(rows).round(5).to_string(index=False))
