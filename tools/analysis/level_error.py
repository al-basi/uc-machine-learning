"""Where does the weekly level error of E0226 sit? Dev OOF of the plain average E0222 + E0223.
Oracles at growing resolution show if the error is a slow regime or case by case; the error is then split by unit and
plant and compared with the inputs.
    python tools/analysis/level_error.py
Writes experiments/E0226_blend_222_223/level_error/."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, plant_of
from src.train import micro_auc
from tools.run_exp import load_data

OUT = ROOT / "experiments/E0226_blend_222_223/level_error"
OUT.mkdir(exist_ok=True)
D = load_data(ROOT / "data")
Y_all = D["Y"].astype(np.int8)
n_all, U, H = Y_all.shape
runs = D["train_cases"]["Run No"].to_numpy()
start_all = pd.DatetimeIndex(D["train_cases"]["starttime"])
cols = None


def member(folder):
    oof = pd.read_parquet(ROOT / f"experiments/{folder}/artifacts/oof.parquet")
    c = [k for k in oof.columns if k != "Run No"]
    p = np.clip(oof[c].to_numpy().reshape(len(oof), U, H), 1e-6, 1 - 1e-6)
    return oof["Run No"].to_numpy(), np.log(p / (1 - p))


rr, La = member("E0222_lgbm_lpt_milpq")
rb, Lb = member("E0223_level_lpt_milpq")
assert (rr == rb).all()
L = (La + Lb) / 2
pos = pd.Series(np.arange(len(runs)), index=runs).loc[rr].to_numpy()
Y = Y_all[pos]
start = start_all[pos]
yr = start.year.to_numpy()
plants = np.array([plant_of(g) for g in UNITS])
P = 1 / (1 + np.exp(-L))
share = Y.mean(2)
pred = P.mean(2)
err = pred - share


def shift_to(L, groups, target_on):
    """Adds one logit per group to L so that the group's mean probability equals its true ON share.
    groups: int array of L's shape, 0..k-1. Bisection, all groups at once."""
    k = groups.max() + 1
    g = groups.ravel()
    l = L.ravel()
    t = np.bincount(g, target_on.ravel(), k) / np.bincount(g, minlength=k)
    lo, hi = np.full(k, -30.0), np.full(k, 30.0)
    cnt = np.bincount(g, minlength=k)
    for _ in range(40):
        mid = (lo + hi) / 2
        m = np.bincount(g, 1 / (1 + np.exp(-(l + mid[g]))), k) / cnt
        lo = np.where(m < t, mid, lo)
        hi = np.where(m < t, hi, mid)
    return (l + ((lo + hi) / 2)[g]).reshape(L.shape)


def auc_years(A):
    return {int(y): micro_auc(Y[yr == y], A[yr == y]) for y in (2019, 2020, 2021)}


def line(name, A):
    a = auc_years(A)
    m = np.mean(list(a.values()))
    print(f"{name:42s} {a[2019]:.5f} {a[2020]:.5f} {a[2021]:.5f}  mean {m:.5f}", flush=True)
    return dict(name=name, **{str(k): v for k, v in a.items()}, mean=m)


print(f"{len(rr)} dev cases, unit error |pred - true|: mean {np.abs(err).mean():.4f}")
rows = [line("model", L)]
n = len(L)
c_ix = np.broadcast_to(np.arange(n)[:, None, None], L.shape)
u_ix = np.broadcast_to(np.arange(U)[None, :, None], L.shape)
pl_id = pd.factorize(plants)[0]
p_ix = pl_id[u_ix]
per = lambda f: pd.factorize(f)[0]
ym = per(start.strftime("%Y-%m"))[c_ix]
yq = per(start.year.astype(str) + "Q" + start.quarter.astype(str))[c_ix]
yy = per(start.year)[c_ix]
wk = per(start.strftime("%G-%V"))[c_ix]

print("\nOracle: true mean ON share per group (AUC by year 2019, 2020, 2021)")
for name, g in [("all units together, per year", yy),
                ("per unit, per year", yy * U + u_ix),
                ("per unit, per quarter", yq * U + u_ix),
                ("per unit, per month", ym * U + u_ix),
                ("per unit, per ISO week", wk * U + u_ix),
                ("per case, all units together", c_ix),
                ("per case, per plant", c_ix * U + p_ix),
                ("per case, per unit", c_ix * U + u_ix)]:
    rows.append(line(name, shift_to(L, per(g.ravel()).reshape(L.shape), Y)))
pd.DataFrame(rows).to_csv(OUT / "oracle_resolution.csv", index=False)

print("\nOracle for one unit only (the others stay as they are): gain in micro AUC, and the error of that unit")
L_case_unit = shift_to(L, (c_ix * U + u_ix), Y)
base = np.mean(list(auc_years(L).values()))
rows = []
for j, g in enumerate(UNITS):
    A = L.copy()
    A[:, j] = L_case_unit[:, j]
    gain = np.mean(list(auc_years(A).values())) - base
    e = err[:, j]
    rows.append(dict(unit=g, gain=gain, mae=np.abs(e).mean(), bias=e.mean(), true_share=share[:, j].mean(),
                     corr_pred_true=np.corrcoef(pred[:, j], share[:, j])[0, 1],
                     **{f"mae_{y}": np.abs(e[yr == y]).mean() for y in (2019, 2020, 2021)}))
t = pd.DataFrame(rows).sort_values("gain", ascending=False)
t.to_csv(OUT / "per_unit.csv", index=False)
print(t.round(4).to_string(index=False))
print(f"sum of the gains {t.gain.sum():.5f}, all units at once {np.mean(list(auc_years(L_case_unit).values())) - base:.5f}")

print("\nDoes the error persist? Autocorrelation of (pred - true) over the case lag (cases share days up to lag 6)")
lags = [1, 3, 6, 7, 14, 28, 56, 91, 182, 364]
gap = pd.Series(start).diff().dt.days.to_numpy()
rows = []
for j, g in enumerate(UNITS):
    s = pd.Series(err[:, j], index=start.tz_localize(None) if start.tz is not None else start).asfreq("D")
    rows.append(dict(unit=g, **{f"lag{k}": s.autocorr(k) for k in lags}))
t = pd.DataFrame(rows)
t.to_csv(OUT / "autocorr.csv", index=False)
print(t.round(2).to_string(index=False))

print("\nDo units err together? Correlation of (pred - true) between units, the largest pairs")
C = np.corrcoef(err.T)
iu = np.triu_indices(U, 1)
for k in np.argsort(-np.abs(C[iu]))[:10]:
    print(f"  {UNITS[iu[0][k]]:15s} {UNITS[iu[1][k]]:15s} {C[iu][k]:+.2f}")
np.savez_compressed(OUT / "level_error.npz", runs=rr, err=err, share=share, pred=pred)
print("saved to", OUT)
