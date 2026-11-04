"""Blending and stacking on the fold predictions, against the blend E0276 (0.45 E0266 + 0.45 E0270 + 0.1 E0247).

    python tools/analysis/stack_tests.py

Everything fitted is fitted on two dev years and scored on the third. For the holdout it is fitted on the three dev years and
scored on 2022, whose member predictions come from models trained on the dev years only. That is the clean test: on the dev years
a member's prediction for a training year comes from a model that saw the labels of the scored year.
Writes experiments/STACK_TESTS.json.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.data import UNITS, H  # noqa: E402
from src.train import micro_auc  # noqa: E402
from tools.run_exp import load_data, find_exp, EXP  # noqa: E402

NU = len(UNITS)
DEV = (2019, 2020, 2021)
TREES = ["E0266", "E0267", "E0268", "E0270", "E0250", "E0241", "E0242", "E0244", "E0233", "E0232", "E0234", "E0263", "E0269", "E0249", "E0251"]
NETS = ["E0247", "E0248"]
REF = {"E0266": 0.45, "E0270": 0.45, "E0247": 0.1}
PLANT = np.array([u.split("_G")[0] for u in UNITS])
t0 = time.time()


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load(member, name, run_nos):
    df = pd.read_parquet(find_exp(member) / "artifacts" / name).set_index("Run No")
    return logit(df.loc[run_nos].to_numpy(np.float64))


D = load_data(ROOT / "data")
Y = D["Y"].reshape(len(D["Y"]), -1).astype(np.int8)
oof0 = pd.read_parquet(find_exp("E0266") / "artifacts" / "oof.parquet")
run_nos = oof0["Run No"].to_numpy()
idx = run_nos - 1
years = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()[idx]
y = Y[idx]
hr = pd.read_parquet(find_exp("E0266") / "artifacts" / "holdout_pred.parquet")["Run No"].to_numpy()
yh = Y[hr - 1]
MEMBERS = []
L, LH = {}, {}
for m in TREES + NETS:
    try:
        L[m], LH[m] = load(m, "oof.parquet", run_nos), load(m, "holdout_pred.parquet", hr)
        MEMBERS.append(m)
    except Exception as e:
        print("left out", m, str(e)[:80], flush=True)
print("members", MEMBERS, f"{time.time() - t0:.0f} s", flush=True)


def blend(Ls, w):
    return sum(wi * Ls[m] for m, wi in w.items())


REF_DEV = blend(L, REF)
REF_H = blend(LH, REF)
ref_year = {yr: micro_auc(y[years == yr], REF_DEV[years == yr]) for yr in DEV}
ref_hold = micro_auc(yh, REF_H)
ref_mean = float(np.mean(list(ref_year.values())))
print("REF E0276", {k: round(v, 5) for k, v in ref_year.items()}, "dev", round(ref_mean, 5), "holdout", round(ref_hold, 5), flush=True)
RES = {"ref": {"years": ref_year, "dev": ref_mean, "holdout": ref_hold}}


def report(name, per_year, hold, extra=None):
    dev = float(np.mean(list(per_year.values())))
    gains = [per_year[yr] - ref_year[yr] for yr in DEV]
    print(f"{name:36s} dev {dev:.5f} ({dev - ref_mean:+.5f}: " + " ".join(f"{g:+.5f}" for g in gains) + f") holdout {hold:.5f} ({hold - ref_hold:+.5f})"
          + (f"  {extra}" if extra else "") + f"  [{time.time() - t0:.0f} s]", flush=True)
    RES[name] = {"years": per_year, "dev": dev, "holdout": hold, "gain_dev": dev - ref_mean, "gain_years": gains, "gain_holdout": hold - ref_hold, "extra": str(extra) if extra else None}


def nested(fit_apply):
    """fit_apply(train mask or None for all dev, (arrays to apply)) -> scores for each dev year and the holdout."""
    per_year = {}
    info = []
    for yr in DEV:
        p, i = fit_apply(years != yr, years == yr, False)
        per_year[yr] = micro_auc(y[years == yr], p)
        info.append(i)
    p, i = fit_apply(years > 0, None, True)
    return per_year, micro_auc(yh, p), info + [i]


# 1. Hill climbing with replacement over all members
def hill(names, tr, steps=60, sub=6):
    S = {m: L[m][tr][:, ::sub].ravel() for m in names}
    ys = y[tr][:, ::sub].ravel()
    cur, counts, last = np.zeros(len(ys)), {}, -1.0
    for step in range(steps):
        scores = {m: micro_auc(ys, (cur * step + S[m]) / (step + 1)) for m in names}
        best = max(scores, key=scores.get)
        if scores[best] <= last + 1e-7 and step >= 4:
            break
        cur = (cur * step + S[best]) / (step + 1)
        counts[best] = counts.get(best, 0) + 1
        last = scores[best]
    tot = sum(counts.values())
    return {m: c / tot for m, c in counts.items()}


def hill_test(names):
    def f(tr, va, hold):
        w = hill(names, tr)
        return blend(LH if hold else {m: L[m][va] for m in w}, w), {k: round(v, 3) for k, v in w.items()}
    return f


a, b, i = nested(hill_test(MEMBERS))
report("hill climb, all members", a, b, i[-1])
a, b, i = nested(hill_test(["E0266", "E0268", "E0270", "E0247"]))
report("hill climb, 4 members", a, b, i[-1])
a, b, i = nested(hill_test(["E0266", "E0267", "E0268", "E0270", "E0247", "E0248"]))
report("hill climb, 6 newest", a, b, i[-1])

# 2. Other averages of the same three members
prob = lambda Ls: 1 / (1 + np.exp(-Ls))  # noqa: E731
a = {yr: micro_auc(y[years == yr], sum(w * prob(L[m][years == yr]) for m, w in REF.items())) for yr in DEV}
report("probability average", a, micro_auc(yh, sum(w * prob(LH[m]) for m, w in REF.items())))


def rankn(x):
    return x.ravel().argsort().argsort().reshape(x.shape) / x.size


a = {yr: micro_auc(y[years == yr], sum(w * rankn(L[m][years == yr]) for m, w in REF.items())) for yr in DEV}
report("rank average", a, micro_auc(yh, sum(w * rankn(LH[m]) for m, w in REF.items())))

# 3. Logistic stacking: global weights, per unit calibration of the blend, per plant weights
M3 = ["E0266", "E0270", "E0247"]


def lr_fit(X, t):
    return LogisticRegression(C=1e4, max_iter=300).fit(X, t)


def global_lr(tr, va, hold):
    sub = 6
    X = np.stack([L[m][tr][:, ::sub].ravel() for m in M3], 1)
    m = lr_fit(X, y[tr][:, ::sub].ravel())
    A = LH if hold else {k: L[k][va] for k in M3}
    return sum(c * A[k] for c, k in zip(m.coef_[0], M3)), np.round(m.coef_[0], 3).tolist()


a, b, i = nested(global_lr)
report("logistic, 3 members", a, b, i[-1])


def per_unit_calib(tr, va, hold):
    B = REF_DEV[tr].reshape(-1, NU, H)
    t = y[tr].reshape(-1, NU, H)
    A = (REF_H if hold else REF_DEV[va]).reshape(-1, NU, H).copy()
    out = []
    for u in range(NU):
        m = lr_fit(B[:, u, ::2].ravel()[:, None], t[:, u, ::2].ravel())
        A[:, u] = m.intercept_[0] + m.coef_[0][0] * A[:, u]
        out.append((round(float(m.intercept_[0]), 3), round(float(m.coef_[0][0]), 3)))
    return A.reshape(len(A), -1), out


a, b, i = nested(per_unit_calib)
report("per unit calibration of E0276", a, b, i[-1])


def per_unit_shift(tr, va, hold):
    B = REF_DEV[tr].reshape(-1, NU, H)
    t = y[tr].reshape(-1, NU, H)
    A = (REF_H if hold else REF_DEV[va]).reshape(-1, NU, H).copy()
    for u in range(NU):
        lo, hi = -2.0, 2.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(B[:, u] + mid)))).mean() < t[:, u].mean():
                lo = mid
            else:
                hi = mid
        A[:, u] += (lo + hi) / 2
    return A.reshape(len(A), -1), None


a, b, _ = nested(per_unit_shift)
report("per unit shift of E0276", a, b)


def per_plant_lr(tr, va, hold):
    src = LH if hold else {k: L[k][va] for k in M3}
    out = np.zeros_like(src[M3[0]])
    plants = PLANT
    for p in np.unique(plants):
        u = np.flatnonzero(plants == p)
        cols = (u[:, None] * H + np.arange(H)).ravel()
        X = np.stack([L[k][tr][:, cols][:, ::3].ravel() for k in M3], 1)
        m = lr_fit(X, y[tr][:, cols][:, ::3].ravel())
        out[:, cols] = m.intercept_[0] + sum(c * src[k][:, cols] for c, k in zip(m.coef_[0], M3))
    return out, None


a, b, _ = nested(per_plant_lr)
report("logistic per plant", a, b)


# 4. Smoothing over neighbouring hours
def smooth(A, beta):
    A = A.reshape(-1, NU, H)
    prev = np.concatenate([A[..., :1], A[..., :-1]], -1)
    nxt = np.concatenate([A[..., 1:], A[..., -1:]], -1)
    return (A + beta * ((prev + nxt) / 2 - A)).reshape(len(A), -1)


for beta in (0.1, 0.2, 0.4):
    a = {yr: micro_auc(y[years == yr], smooth(REF_DEV[years == yr], beta)) for yr in DEV}
    report(f"smoothing beta {beta}", a, micro_auc(yh, smooth(REF_H, beta)))


# 5. LightGBM as level 2
def meta_x(Ls, names):
    B = sum(REF[m] * Ls[m] for m in REF).reshape(-1, NU, H)
    n = len(B)
    cols = [Ls[m].ravel() for m in names]
    cols += [B.ravel(), np.std(np.stack([Ls[m] for m in names]), 0).ravel()]
    cols += [np.broadcast_to(np.arange(NU)[None, :, None], B.shape).ravel(), np.broadcast_to(np.arange(H)[None, None, :], B.shape).ravel()]
    cols += [np.broadcast_to(B.mean(-1, keepdims=True), B.shape).ravel(), np.broadcast_to(B.mean(1, keepdims=True), B.shape).ravel()]
    cols += [np.concatenate([B[..., :1], B[..., :-1]], -1).ravel(), np.concatenate([B[..., 1:], B[..., -1:]], -1).ravel()]
    cols += [(B.argsort(-1).argsort(-1) / (H - 1)).ravel()]
    return np.stack(cols, 1).astype(np.float32), B.ravel()


META = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 2000, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "seed": 0, "num_threads": 16}


def meta_test(names, residual, rounds, params=None):
    p = dict(META, **(params or {}))

    def f(tr, va, hold):
        X, B = meta_x({m: L[m][tr] for m in names}, names)
        ds = lgb.Dataset(X, label=y[tr].ravel(), init_score=B if residual else None, categorical_feature=[len(names) + 2], free_raw_data=True)
        m = lgb.train(p, ds, num_boost_round=rounds)
        A = LH if hold else {k: L[k][va] for k in names}
        Xa, Ba = meta_x(A, names)
        out = m.predict(Xa, raw_score=True) + (Ba if residual else 0)
        return out.reshape(-1, NU * H), None
    return f


a, b, _ = nested(meta_test(M3, False, 300))
report("LightGBM stack, 3 members", a, b)
a, b, _ = nested(meta_test(M3, True, 200, {"num_leaves": 15, "learning_rate": 0.02, "min_data_in_leaf": 5000}))
report("LightGBM on the residual, 3 members", a, b)
a, b, _ = nested(meta_test(["E0266", "E0267", "E0268", "E0270", "E0247", "E0248"], True, 200, {"num_leaves": 15, "learning_rate": 0.02, "min_data_in_leaf": 5000}))
report("LightGBM on the residual, 6 members", a, b)


# 6. Weekly level: predict the weekly ON share per (case, unit) from the weekly means of the members, and shift the hours to it
def week_x(Ls, names):
    B = sum(REF[m] * Ls[m] for m in REF).reshape(-1, NU, H)
    wk = (1 / (1 + np.exp(-B))).mean(-1)
    n = len(B)
    cols = [(1 / (1 + np.exp(-Ls[m].reshape(-1, NU, H)))).mean(-1).ravel() for m in names]
    cols.append(np.repeat(wk, NU, 0).ravel() if False else wk.ravel())
    cols.append(np.broadcast_to(np.arange(NU)[None, :], (n, NU)).ravel())
    Z = np.repeat(wk[:, None, :], NU, 1).reshape(n * NU, NU)
    return np.column_stack(cols + [Z]).astype(np.float32), B


def shift_to(B, target, alpha):
    lo, hi = -12 * np.ones(B.shape[:2]), 12 * np.ones(B.shape[:2])
    for _ in range(30):
        mid = (lo + hi) / 2
        up = (1 / (1 + np.exp(-(B + mid[..., None])))).mean(-1) < target
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return (B + alpha * ((lo + hi) / 2)[..., None]).reshape(len(B), -1)


W = {"objective": "cross_entropy", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
     "lambda_l2": 5.0, "verbose": -1, "seed": 0, "num_threads": 16}


def week_preds(names, tr, va, hold):
    X, _ = week_x({m: L[m][tr] for m in names}, names)
    t = y[tr].reshape(-1, NU, H).mean(-1).ravel()
    m = lgb.train(W, lgb.Dataset(X, label=t, categorical_feature=[len(names) + 1]), num_boost_round=300)
    A = LH if hold else {k: L[k][va] for k in names}
    Xa, Ba = week_x(A, names)
    return np.clip(m.predict(Xa).reshape(-1, NU), 1e-4, 1 - 1e-4), Ba


for alpha in (0.25, 0.5, 1.0):
    def f(tr, va, hold, alpha=alpha):
        tg, Ba = week_preds(M3, tr, va, hold)
        return shift_to(Ba, tg, alpha), None
    a, b, _ = nested(f)
    report(f"weekly level stack, alpha {alpha}", a, b)


# 7. How many seeds the network needs, from the seed predictions in the fold files
def nn_seeds(k):
    d = find_exp("E0247") / "artifacts"
    tr = 0.45 * L["E0266"] + 0.45 * L["E0270"]
    per_year = {}
    for yr in DEV:
        f = np.load(d / f"fold_{yr}.npz")
        pos = {v: i for i, v in enumerate(f["va"])}
        order = [pos[i] for i in idx[years == yr]]
        p = f["pred"][:k].mean(0)[order]
        per_year[yr] = micro_auc(y[years == yr], tr[years == yr] + 0.1 * logit(p))
    f = np.load(d / "fold_2022.npz")
    pos = {v: i for i, v in enumerate(f["va"])}
    order = [pos[i] for i in hr - 1]
    p = f["pred"][:k].mean(0)[order]
    return per_year, micro_auc(yh, 0.45 * LH["E0266"] + 0.45 * LH["E0270"] + 0.1 * logit(p))


for k in (1, 2, 3):
    a, b = nn_seeds(k)
    report(f"network with {k} seed(s) at weight 0.1", a, b)

# 8. Weight of the network, fixed over all years
for w in (0.05, 0.1, 0.15, 0.2, 0.3):
    W3 = {"E0266": (1 - w) / 2, "E0270": (1 - w) / 2, "E0247": w}
    a = {yr: micro_auc(y[years == yr], blend({m: L[m][years == yr] for m in W3}, W3)) for yr in DEV}
    report(f"network weight {w}", a, micro_auc(yh, blend(LH, W3)))

(EXP / "STACK_TESTS.json").write_text(json.dumps(RES, indent=1, default=str))
print("end", f"{time.time() - t0:.0f} s")
