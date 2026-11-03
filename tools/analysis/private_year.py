"""Private is 2024 and public is 2023. How do those years look next to the years we train and validate on, from the inputs only,
and how do the models score on the validation cases that look most like each of them?
    python tools/analysis/private_year.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

D = pd.read_pickle(ROOT / "cache/tensors.pkl")
T = D["T"]
st = pd.DatetimeIndex(T["start"])
year = st.year.to_numpy()
P = T["P"].astype(np.float64)
Y_all = D["Y"].astype(np.int8)
runs = D["train_cases"]["Run No"].to_numpy()
LM = np.load(ROOT / "cache/lpt_v1.npz")["m"]
near = (np.abs(LM) < 2).mean(2)

day_range = (P.reshape(len(P), 7, 24).max(2) - P.reshape(len(P), 7, 24).min(2)).mean(1)
tab = pd.DataFrame({"year": year, "price": P.mean(1), "week_std": P.std(1), "day_range": day_range, "min_price": P.min(1),
                    "neg_hours": (P < 0).mean(1), "near_rows": (near >= 0.15).mean(1)})
print("Mean per case by year")
print(tab.groupby("year").mean().round(3).to_string())

# standardised (mean price, week std, day range) in log scale, each validation case against the cases of a test year
F = np.log1p(np.maximum(np.stack([P.mean(1), P.std(1), day_range], 1), 0))
mu, sd = F[year <= 2022].mean(0), F[year <= 2022].std(0)
F = (F - mu) / sd


def member(f, name):
    o = pd.read_parquet(ROOT / f"experiments/{f}/artifacts/{name}.parquet")
    c = [k for k in o.columns if k != "Run No"]
    p = np.clip(o[c].to_numpy().reshape(len(o), 14, 168), 1e-6, 1 - 1e-6)
    return o["Run No"].to_numpy(), np.log(p / (1 - p))


parts = {}
for name in ("oof", "holdout_pred"):
    r, a1 = member("E0232_lgbm_lpt_milpqn", name)
    _, a2 = member("E0233_level_lpt_milpqn", name)
    _, x = member("E0234_xgb_level_lpt_milpqn", name)
    idx = pd.Series(np.arange(len(runs)), index=runs).loc[r].to_numpy()
    parts[name] = (idx, (a1 + a2) / 2, x)
idx = np.concatenate([parts["oof"][0], parts["holdout_pred"][0]])
A = np.concatenate([parts["oof"][1], parts["holdout_pred"][1]])
X = np.concatenate([parts["oof"][2], parts["holdout_pred"][2]])
y = Y_all[idx]
print(f"\nValidation cases (dev + holdout, each predicted by a model that did not train on its year): {len(idx)}")


def score(k):
    t = y[k].ravel()
    return roc_auc_score(t, A[k].ravel()), roc_auc_score(t, X[k].ravel())


for ty in (2023, 2024):
    tgt = F[year == ty]
    d = np.sqrt(((F[idx][:, None, :] - tgt[None, :, :]) ** 2).sum(2))
    dist = np.sort(d, 1)[:, :20].mean(1)                    # how far a validation case is from the 20 nearest cases of the test year
    far = np.sqrt(((tgt[:, None, :] - F[year <= 2022][None, :, :]) ** 2).sum(2))
    far = np.sort(far, 1)[:, :5].mean(1)                    # how far a test case is from the 5 nearest training cases
    print(f"\n{ty}: distance of its cases to the 5 nearest training cases: median {np.median(far):.2f}, 90 % {np.percentile(far, 90):.2f}, largest {far.max():.2f}; "
          f"for comparison leave one year out within training is computed below")
    k = np.argsort(dist)[:300]
    v = year[idx[k]]
    a, b = score(k)
    print(f"  the 300 validation cases most like {ty}: by year {dict(zip(*np.unique(v, return_counts=True)))}")
    print(f"  LightGBM blend {a:.5f}, XGBoost {b:.5f}, gap {a - b:+.5f}, near-threshold rows {(near[idx[k]] >= 0.15).mean():.3f}")

for y0 in range(2019, 2023):
    tr = F[(year <= 2022) & (year != y0)]
    te = F[year == y0]
    far = np.sqrt(((te[:, None, :] - tr[None, :, :]) ** 2).sum(2))
    far = np.sort(far, 1)[:, :5].mean(1)
    print(f"{y0} against the other training years: median {np.median(far):.2f}, 90 % {np.percentile(far, 90):.2f}, largest {far.max():.2f}")

print("\nPer validation year")
for y0 in (2019, 2020, 2021, 2022):
    k = np.flatnonzero(year[idx] == y0)
    a, b = score(k)
    print(f"  {y0}: LightGBM blend {a:.5f}, XGBoost {b:.5f}, gap {a - b:+.5f}")
