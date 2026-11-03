"""Is the weekly level error of E0226 information we lack or noise in the SHOP runs? Neighbouring cases share 144 hours, so
the change of the true ON share on those hours between two cases shows how much SHOP itself moves from one day to the
next, next to how much the model and the MILP move. Then the error against the inputs. Dev OOF, E0222 + E0223.
    python tools/analysis/level_noise.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, RES, INTAKE, plant_of
from src.train import micro_auc
from tools.run_exp import load_data
from tools.analysis.level_error import L, Y, P, err, share, pred, pos, start, yr, shift_to, auc_years, U, H, OUT

D = load_data(ROOT / "data")
T = D["T"]
zq = np.load(ROOT / "cache/milpq_v1.npz")
zt = np.load(ROOT / "cache/lpt_v1.npz")
MU, LM = zq["u"][pos], zt["m"][pos]
LS = (LM > 0).mean(2)                                         # weekly share of the LP margin
MS = np.nan_to_num(MU, nan=0.0).mean(2)                       # weekly share of the MILP

prev = np.flatnonzero((start[1:] - start[:-1]) == pd.Timedelta("1D")) + 1
print(f"\n{len(prev)} dev cases whose previous case started the day before")
a = lambda A: A[prev][:, :, :144].mean(2)                     # case i, the 144 hours it shares with case i-1
b = lambda A: A[prev - 1][:, :, 24:].mean(2)                  # case i-1, the same clock hours
rows = []
for j, g in enumerate(UNITS):
    rows.append(dict(unit=g,
                     truth_moves=np.abs(a(Y) - b(Y))[:, j].mean(),
                     model_moves=np.abs(a(P) - b(P))[:, j].mean(),
                     milp_moves=np.abs(a(MU) - b(MU))[:, j].mean(),
                     model_err=np.abs(a(P) - a(Y))[:, j].mean(),
                     prev_truth_err=np.abs(b(Y) - a(Y))[:, j].mean(),
                     same_hours=(Y[prev][:, j, :144] == Y[prev - 1][:, j, 24:]).mean(),
                     corr_moves=np.corrcoef((a(P) - b(P))[:, j], (a(Y) - b(Y))[:, j])[0, 1]))
t = pd.DataFrame(rows)
print("Shared 144 hours. truth_moves: |true share in case i - in case i-1|, model_moves and milp_moves the same for those;")
print("model_err: |model - truth| in case i; same_hours: share of hours with the same label; corr_moves: model move vs true move")
print(t.round(4).to_string(index=False))
print("mean", t.drop(columns="unit").mean().round(4).to_dict())
t.to_csv(OUT / "neighbour_moves.csv", index=False)

print("\nThe true level of a neighbour case instead of the case's own (AUC on the cases with both neighbours, by year)")
both = np.flatnonzero(((start[1:-1] - start[:-2]) == pd.Timedelta("1D")) & ((start[2:] - start[1:-1]) == pd.Timedelta("1D"))) + 1
n = len(L)
c_ix = np.broadcast_to(np.arange(n)[:, None, None], L.shape)
u_ix = np.broadcast_to(np.arange(U)[None, :, None], L.shape)


def shift_each(Lc, target):
    """One logit per (case, unit) so that the mean probability of each equals target (cases, U)."""
    b = np.zeros(target.shape)
    lo, hi = b - 30, b + 30
    for _ in range(40):
        mid = (lo + hi) / 2
        m = (1 / (1 + np.exp(-(Lc + mid[:, :, None])))).mean(2)
        lo = np.where(m < target, mid, lo)
        hi = np.where(m < target, hi, mid)
    return Lc + ((lo + hi) / 2)[:, :, None]


def by_year(A, idx):
    v = [micro_auc(Y[idx][yr[idx] == y], A[yr[idx] == y]) for y in (2019, 2020, 2021)]
    return " ".join(f"{x:.5f}" for x in v) + f"  mean {np.mean(v):.5f}"


own = share[both]
prev_s = share[both - 1]
next_s = share[both + 1]
print("model                               ", by_year(L[both], both))
print("true level of the case itself       ", by_year(shift_each(L[both], own), both))
print("true level of the previous case     ", by_year(shift_each(L[both], prev_s), both))
print("true level of the next case         ", by_year(shift_each(L[both], next_s), both))
print("mean of the true level of both      ", by_year(shift_each(L[both], (prev_s + next_s) / 2), both))
print(f"MAE of the level: model {np.abs(pred[both] - own).mean():.4f}, previous case {np.abs(prev_s - own).mean():.4f}, "
      f"next {np.abs(next_s - own).mean():.4f}, mean of both {np.abs((prev_s + next_s) / 2 - own).mean():.4f}")

print("\nThe model's level from the neighbouring cases, inputs only (no labels), would work on the test set too")
smooth = (pred[both - 1] + pred[both] + pred[both + 1]) / 3
print("mean of the model's level over i-1, i, i+1", by_year(shift_each(L[both], smooth), both), f" MAE {np.abs(smooth - own).mean():.4f}")

print("\nError of the level against the inputs, per unit: rank correlation with |error| and with the signed error")
Pc = T["P"][pos]
inp = {"LP margin near 0, share of hours |m| < 2": (np.abs(LM) < 2).mean(2),
       "price std in the week": np.repeat(Pc.std(1)[:, None], U, 1),
       "mean price": np.repeat(Pc.mean(1)[:, None], U, 1),
       "|LP share - MILP share|": np.abs(LS - MS),
       "true share near 0 or 1 (s(1-s))": share * (1 - share),
       "predicted p(1-p), mean over hours": (P * (1 - P)).mean(2)}
e_abs = pd.DataFrame(np.abs(err)).rank()
rows = []
for name, v in inp.items():
    r = pd.DataFrame(v).rank().corrwith(e_abs)
    rows.append(dict(input=name, all_units=r.mean(), Haukeli=r[UNITS.index("Haukeli_G1")], Vinje3=r[UNITS.index("Vinje_G3")], Hogga=r[UNITS.index("Hogga_G1")], Tokke2=r[UNITS.index("Tokke_G2")]))
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nHow the error grows with the hours near the threshold (LP margin within 2 EUR/MWh), all units")
near = (np.abs(LM) < 2).mean(2).ravel()
e = np.abs(err).ravel()
q = pd.qcut(near, 5, duplicates="drop")
print(pd.DataFrame({"near": near, "abs_err": e}).groupby(q, observed=True).agg(near=("near", "mean"), abs_err=("abs_err", "mean"), n=("near", "size")).round(4).to_string())
top = np.argsort(-e)
print(f"largest 5 % of the (case, unit) errors hold {e[top[:len(e) // 20]].sum() / e.sum():.1%} of the total error")

print("\nThe common part of the error per case (mean over the units): the worst dev cases")
common = err.mean(1)
w = np.argsort(-np.abs(common))[:12]
print(pd.DataFrame({"start": start[w].strftime("%Y-%m-%d"), "common_err": common[w].round(3), "true_mean_share": share[w].mean(1).round(3),
                    "price": Pc[w].mean(1).round(1), "lp_share": LS[w].mean(1).round(3), "milp_share": MS[w].mean(1).round(3)}).to_string(index=False))
print(f"share of the variance of the unit errors that is common to the case: {common.var() / err.var(0).mean():.1%}")
print("mean abs common error per month of the year")
print(pd.Series(np.abs(common)).groupby(start.month).mean().round(4).to_dict())
