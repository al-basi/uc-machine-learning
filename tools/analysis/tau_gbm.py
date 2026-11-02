"""Learn the weekly price threshold tau(case, unit) directly with a LightGBM on case-level rows and a custom objective
that sees all 168 hours: sum_h BCE(y_h, sigmoid((z_h - tau) / s)), z = asinh(price / 10). Compared with the current stage 1
(weekly ON share, turned into a threshold through that week's price quantile) on the same folds and features.

    python tools/analysis/tau_gbm.py
"""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import lightgbm as lgb
import yaml
from src.data import UNITS, RES, INTAKE, plant_of, H
from src.features import build_matrix, unit_static
from src.folds import make_folds
from src.train import micro_auc
from tools.run_exp import load_data

NU = len(UNITS)
D = load_data(ROOT / "data")
T, Y = D["T"], D["Y"].astype(np.float32)
n_tr = len(Y)
S = unit_static(D["topology"])
cfg = yaml.safe_load(next(iter((ROOT / "experiments").glob("E0202_*/config.yaml"))).read_text())
t0 = time.time()
X, names = build_matrix(T, S, cfg["features"]["groups"])
n_all = len(T["P"])
A = X.reshape(n_all, NU, H, -1).mean(2)                     # weekly means, (cases, units, F)
del X
z = np.arcsinh(T["P"].astype(np.float64) / 10)              # (cases, 168)
wv_end = np.arcsinh(T["WV"][:, 7].astype(np.float64) / 10)  # (cases, 17)
wv_start = np.arcsinh(T["WV"][:, 0].astype(np.float64) / 10)
qs = np.quantile(z, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1).T
extra = np.c_[wv_end, wv_start, qs, z.mean(1), z.std(1)]
F = np.concatenate([A, np.repeat(extra[:, None], NU, 1)], 2).astype(np.float32)   # (cases, units, F2)
fn = names + [f"zwve_{r}" for r in RES] + [f"zwvs_{r}" for r in RES] + [f"zq{q}" for q in (5, 25, 50, 75, 95)] + ["zmean", "zstd"]
init = np.stack([wv_end[:, RES.index(INTAKE[plant_of(u)])] for u in UNITS], 1)     # start from the intake water value
print("case features", F.shape, f"{time.time() - t0:.0f} s", flush=True)
dev_idx, hold_idx, folds = make_folds(D["train_cases"]["starttime"])
PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=30, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, max_bin=255, num_threads=int(__import__("os").environ.get("OMP_NUM_THREADS", 16)), verbose=-1)
ROUNDS = [300, 600, 1000, 1500]


def rows(idx):
    return (idx[:, None] * NU + np.arange(NU)).ravel()


def make_obj(zr, yr, s):
    def obj(pred, ds):
        tau = pred[:, None]
        sig = 1 / (1 + np.exp(-(zr - tau) / s))
        g = ((sig - yr) * (-1 / s)).sum(1)
        h = (np.maximum(sig * (1 - sig), 0.02) / s ** 2).sum(1)
        return g, h
    return obj


def score_tau(tau, idx):
    """tau (len(idx), 14) -> hourly score z - tau"""
    return z[idx][:, None, :] - tau[:, :, None]


def report(name, tau, idx):
    sc = score_tau(tau, idx)
    yv = Y[idx]
    share = (sc > 0).mean(2)
    return (micro_auc(yv, sc), np.sqrt(((share - yv.mean(2)) ** 2).mean(0)).mean())


out = {}
Fflat = F.reshape(-1, F.shape[-1])
zrow = np.repeat(z, NU, 0)
yrow = np.zeros((n_all * NU, H), np.float32)
yrow[:n_tr * NU] = Y.reshape(-1, H)
for s in (0.1, 0.2):
    for tr, va, year in folds + [(dev_idx, hold_idx, 2022)]:
        rt, rv = rows(tr), rows(va)
        t1 = time.time()
        ds = lgb.Dataset(Fflat[rt], feature_name=fn, categorical_feature=["unit_id"], init_score=init.reshape(-1)[rt], free_raw_data=False)
        m = lgb.train(dict(PARAMS, objective=make_obj(zrow[rt], yrow[rt], s)), ds, num_boost_round=ROUNDS[-1])
        msg = []
        for r in ROUNDS:
            tau = (init.reshape(-1)[rv] + m.predict(Fflat[rv], num_iteration=r)).reshape(len(va), NU)
            auc, lv = report("", tau, va)
            msg.append(f"r{r}: {auc:.5f} (lvl {lv:.3f})")
        out[(s, year)] = tau
        print(f"tau s={s} {year}: " + " | ".join(msg) + f" [{time.time() - t1:.0f}s]", flush=True)
        if s == 0.1:
            print("   per unit", np.round([micro_auc(Y[va][:, u:u + 1], score_tau(tau, va)[:, u:u + 1]) for u in range(NU)], 3).tolist(), flush=True)
# current stage-1 target: weekly share, then the threshold through this week's price quantile
share_t = yrow.mean(1)
for tr, va, year in folds + [(dev_idx, hold_idx, 2022)]:
    rt, rv = rows(tr), rows(va)
    m = lgb.train(dict(PARAMS, objective="cross_entropy"), lgb.Dataset(Fflat[rt], label=share_t[rt], feature_name=fn, categorical_feature=["unit_id"]), num_boost_round=600)
    q = m.predict(Fflat[rv]).reshape(len(va), NU)
    tau = np.stack([[np.quantile(z[c], 1 - q[i, u]) for u in range(NU)] for i, c in enumerate(va)])
    auc, lv = report("", tau, va)
    print(f"share->quantile {year}: {auc:.5f} (lvl {lv:.3f})", flush=True)
# oracle: best weekly threshold per (case, unit)
zz = np.load(ROOT / "cache/tau_inverse.npz")
for tr, va, year in folds + [(dev_idx, hold_idx, 2022)]:
    tau = np.arcsinh(zz["tau"][va] / 10)
    print(f"oracle tau {year}: {report('', tau, va)[0]:.5f}", flush=True)
np.savez_compressed(ROOT / "cache/tau_gbm_cv.npz", **{f"s{s}_{y}": v for (s, y), v in out.items()})
