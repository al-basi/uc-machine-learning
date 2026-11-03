"""How exact must the threshold be in the weeks that carry the level error? For each (case, unit) the shift of the LP margin
(EUR/MWh) that gives the true number of ON hours, the same for the model's level, and what the shift follows. Dev OOF.
    python tools/analysis/level_threshold.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, RES, INTAKE, OUTLET, plant_of
from src.features import MAX_VOL, unit_static
from tools.run_exp import load_data
from tools.analysis.level_error import L, Y, P, err, share, pred, pos, start, yr, U, H, OUT

D = load_data(ROOT / "data")
T = D["T"]
LM = np.load(ROOT / "cache/lpt_v1.npz")["m"][pos].astype(np.float64)
LPF = np.load(ROOT / "cache/lpt_v1.npz")["pf"][pos]
MU = np.nan_to_num(np.load(ROOT / "cache/milpq_v1.npz")["u"][pos], nan=0.0)
Pc = T["P"][pos]
S = np.sort(LM, 2)


def tau_of(share_):
    """Margin level above which the given share of hours lies; nan when all hours are ON or all OFF."""
    k = np.rint(share_ * H).astype(int)
    out = np.full(share_.shape, np.nan)
    ok = (k > 0) & (k < H)
    a, b = np.nonzero(ok)
    out[a, b] = 0.5 * (S[a, b, H - k[a, b] - 1] + S[a, b, H - k[a, b]])
    return out


tau = tau_of(share)
tau_m = tau_of(pred)
near = (np.abs(LM) < 2).mean(2)
in_idx = [RES.index(INTAKE[plant_of(g)]) for g in UNITS]
wve = T["WV"][pos, 7][:, in_idx]
d = tau_m - tau
hi = near >= 0.15                                       # the weeks with many hours within 2 EUR/MWh of the threshold

print("Level MAE by the source, only (case, unit) with at least 15 % of the hours within 2 EUR/MWh, and the rest")
for name, m in (("near threshold", hi), ("the rest", ~hi)):
    print(f"  {name:15s} n {m.sum():6d}  LP {np.abs((LM > 0).mean(2) - share)[m].mean():.4f}  LP fraction {np.abs(LPF.mean(2) - share)[m].mean():.4f}  "
          f"MILP {np.abs(MU.mean(2) - share)[m].mean():.4f}  model {np.abs(err)[m].mean():.4f}")
print(f"  share of the total level error in the near-threshold rows: {np.abs(err)[hi].sum() / np.abs(err).sum():.1%}")

rows = []
for j, g in enumerate(UNITS):
    m = hi[:, j] & np.isfinite(d[:, j])
    w = np.where(wve[:, j] > 1, wve[:, j], np.nan)
    rows.append(dict(unit=g, n=int(m.sum()), tau_mean=np.nanmean(tau[m, j]), tau_median_abs=np.nanmedian(np.abs(tau[m, j])),
                     model_gap_median=np.nanmedian(np.abs(d[m, j])), model_gap_p90=np.nanpercentile(np.abs(d[m, j]), 90),
                     gap_pct_of_wv=np.nanmedian(np.abs(d[m, j]) / w[m]) * 100,
                     err_per_eur=np.nanmedian(np.abs(err[m, j]) / np.maximum(np.abs(d[m, j]), 0.05))))
t = pd.DataFrame(rows)
print("\nNear-threshold rows: tau = margin shift that gives the true level (EUR/MWh), model_gap = |shift of the model's level - tau|")
print(t.round(3).to_string(index=False))
t.to_csv(OUT / "threshold_gap.csv", index=False)

print("\nWhat does tau follow? Rank correlation in the near-threshold rows (LP physics errors would show as a clear pattern)")
fill = lambda c: T["VOL"][pos, 0][:, [RES.index(r) for r in c]]
unit_static(D["topology"])
res_of = [INTAKE[plant_of(g)] for g in UNITS]
out_of = [OUTLET[plant_of(g)] for g in UNITS]
mv = np.array([MAX_VOL[r] for r in res_of])
fi = fill(res_of) / mv
fo = np.stack([T["VOL"][pos, 0, RES.index(r)] / MAX_VOL[r] if r in RES else np.full(len(pos), np.nan) for r in out_of], 1)
dv = (T["VOL"][pos, 7][:, in_idx] - T["VOL"][pos, 0][:, in_idx]) / mv
inp = {"tau of the model": tau_m, "price mean": np.repeat(Pc.mean(1)[:, None], U, 1), "price std": np.repeat(Pc.std(1)[:, None], U, 1),
       "water value intake": wve, "intake fill": fi, "outlet fill": fo, "intake change in the week (future)": dv,
       "true share": share, "LP share": (LM > 0).mean(2), "MILP share": MU.mean(2)}
rows = []
for name, v in inp.items():
    row = dict(input=name)
    for j, g in enumerate(UNITS):
        m = hi[:, j] & np.isfinite(tau[:, j]) & np.isfinite(v[:, j])
        row[g.replace("_G", "")] = pd.Series(tau[m, j]).corr(pd.Series(v[m, j]), method="spearman") if m.sum() > 30 else np.nan
    rows.append(row)
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nThe same for the part the model misses (tau of the model - tau)")
rows = []
for name, v in inp.items():
    if name == "tau of the model":
        continue
    row = dict(input=name)
    for j, g in enumerate(UNITS):
        m = hi[:, j] & np.isfinite(d[:, j]) & np.isfinite(v[:, j])
        row[g.replace("_G", "")] = pd.Series(d[m, j]).corr(pd.Series(v[m, j]), method="spearman") if m.sum() > 30 else np.nan
    rows.append(row)
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nNear-threshold rows and the level error by year and month (mean abs error, share of rows near the threshold)")
g = pd.DataFrame({"ym": np.repeat(start.strftime("%Y-%m"), U), "abs": np.abs(err).ravel(), "hi": hi.ravel()}).groupby("ym").agg(abs=("abs", "mean"), hi=("hi", "mean"))
print(g.sort_values("abs", ascending=False).head(10).round(3).T.to_string())
