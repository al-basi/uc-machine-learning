"""The largest weekly level errors of E0226 on dev and the 2022 holdout: runs of neighbouring cases where a unit sits far from
what the model and the MILP expect, e.g. off for days at a high price (an outage that is not in the inputs would look like that).
    python tools/analysis/level_events.py"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS
from tools.run_exp import load_data

D = load_data(ROOT / "data")
Y_all = D["Y"].astype(np.int8)
runs = D["train_cases"]["Run No"].to_numpy()
st = pd.DatetimeIndex(D["train_cases"]["starttime"])
MU = np.nan_to_num(np.load(ROOT / "cache/milpq_v1.npz")["u"], nan=0.0)
Pr = D["T"]["P"]


def member(f, name):
    o = pd.read_parquet(ROOT / f"experiments/{f}/artifacts/{name}.parquet")
    c = [k for k in o.columns if k != "Run No"]
    return o["Run No"].to_numpy(), o[c].to_numpy().reshape(len(o), 14, 168)


rows, cases = [], []
for name in ("oof", "holdout_pred"):
    r, a = member("E0222_lgbm_lpt_milpq", name)
    _, b = member("E0223_level_lpt_milpq", name)
    pos = pd.Series(np.arange(len(runs)), index=runs).loc[r].to_numpy()
    cases.append(pd.DataFrame({"i": pos, "pred": list(((a + b) / 2).mean(2))}))
c = pd.concat(cases).sort_values("i")
ii = c.i.to_numpy()
pred = np.stack(c.pred.to_numpy())
s = Y_all[ii].mean(2)
m = MU[ii].mean(2)
e = pred - s
yr = st[ii].year.to_numpy()

print(f"{len(ii)} cases. Sum of |level error| by the truth of the (case, unit):")
for lab, k in (("true share 0 (off all week)", s == 0), ("true share 1 (on all week)", s == 1), ("in between", (s > 0) & (s < 1))):
    print(f"  {lab:28s} rows {k.mean():5.1%}  share of the error {np.abs(e)[k].sum() / np.abs(e).sum():5.1%}  mean |error| {np.abs(e)[k].mean():.4f}")

print("\nOff all week, but the model and the MILP expect the unit to run: runs of neighbouring cases (at least 3 cases)")
for j, g in enumerate(UNITS):
    k = (s[:, j] <= 0.02) & (pred[:, j] >= 0.25) & (m[:, j] >= 0.25)
    gaps = np.flatnonzero(np.diff(np.where(k)[0]) > 1) if k.any() else []
    idx = np.where(k)[0]
    for part in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1) if len(idx) else []:
        if len(part) >= 3:
            rows.append(dict(unit=g, first=st[ii[part[0]]].strftime("%Y-%m-%d"), last=st[ii[part[-1]]].strftime("%Y-%m-%d"), cases=len(part),
                             pred=pred[part, j].mean(), milp=m[part, j].mean(), price=Pr[ii[part]].mean()))
t = pd.DataFrame(rows)
print(t.round(2).to_string(index=False) if len(t) else "  none")

print("\nOn all week, but the model and the MILP expect the unit to stand still")
rows = []
for j, g in enumerate(UNITS):
    k = (s[:, j] >= 0.98) & (pred[:, j] <= 0.75) & (m[:, j] <= 0.75)
    idx = np.where(k)[0]
    for part in np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1) if len(idx) else []:
        if len(part) >= 3:
            rows.append(dict(unit=g, first=st[ii[part[0]]].strftime("%Y-%m-%d"), last=st[ii[part[-1]]].strftime("%Y-%m-%d"), cases=len(part),
                             pred=pred[part, j].mean(), milp=m[part, j].mean(), price=Pr[ii[part]].mean()))
t = pd.DataFrame(rows)
print(t.round(2).to_string(index=False) if len(t) else "  none")

print("\nSum of |error| per year in rows where |error| > 0.2, and what share of that year's error that is")
big = np.abs(e) > 0.2
for y in (2019, 2020, 2021, 2022):
    k = yr == y
    print(f"  {y}: rows {big[k].mean():5.2%}, share of the error {np.abs(e)[k][big[k]].sum() / np.abs(e)[k].sum():5.1%}; truth minus MILP in those rows: mean {(s - m)[k][big[k]].mean():+.3f}, "
          f"model closer than the MILP in {(np.abs(e)[k][big[k]] < np.abs(s - m)[k][big[k]]).mean():.0%}")
