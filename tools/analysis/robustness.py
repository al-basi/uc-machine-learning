"""Which candidates hold up in a year we have not seen, and which pair gives the best max of two.

    python tools/analysis/robustness.py E0246=E0242+E0241 E0235=E0232+E0233 E0234=E0234 NAME=A+B@0.1:C ...

A candidate is a plain logit average of its members; @w:M mixes member M in at weight w. Four views:
1. Score per year with the normal folds (trained on the other years) and with forward folds (trained on earlier years only,
   tools/run_exp.py --fold Y --forward). 2022 is the same in both, since the holdout already trains on earlier years.
2. Pseudo years: draw one of 2019-2022, then 12 months with replacement from that year, the same draw for all candidates.
   Gives the spread of a one year score, how often each candidate is the best, and E[max] for every pair.
3. Covariate weights: a logistic regression on case inputs only (price, inflow, storage, water values) separates a test year
   from 2019-2022; its odds weigh the validation cases. Scores are given for cases that look like 2024 (private), and for
   2023 as a check of the method against the public scores.
4. Disagreement between the test predictions of the candidates, on 2023 and 2024, from their submission files.
Writes experiments/ROBUSTNESS.json.
"""
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from run_exp import load_data  # noqa: E402

YEARS = [2019, 2020, 2021, 2022]
B = 2000


def parse(spec):
    name, rest = spec.split("=")
    w = 0.0
    extra = None
    if "@" in rest:
        rest, x = rest.split("@")
        w, extra = float(x.split(":")[0]), x.split(":")[1]
    return name, rest.split("+"), w, extra


D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8)
n_tr = len(D["train_cases"])
start = pd.DatetimeIndex(D["T"]["start"])
cache = {}


def member(exp, tag, y):
    """Logit of the seed mean of one fold, in the order of its case indices, or None if the fold was not run."""
    if (exp, tag, y) not in cache:
        f = glob.glob(str(ROOT / f"experiments/{exp}_*/artifacts/{tag}_{y}.npz"))
        if not f:
            return None
        z = np.load(f[0])
        p = np.clip(z["pred"].mean(0), 1e-6, 1 - 1e-6)
        cache[(exp, tag, y)] = (z["va"], np.log(p / (1 - p)).astype(np.float32))
    return cache[(exp, tag, y)]


def predict(cand, tag, y):
    _, members, w, extra = cand
    tag = "fold" if y == 2022 else tag
    got = [member(m, tag, y) for m in members]
    if any(g is None for g in got):
        return None, None
    va = got[0][0]
    L = sum(g[1] for g in got) / len(got)
    if extra:
        e = member(extra, tag, y)
        if e is None:
            return None, None
        L = (1 - w) * L + w * e[1]
    return va, L


class Sorted:
    """One candidate on one year, sorted by score, so that a weighted AUC needs only cumulative sums."""

    def __init__(self, L, y, group):
        o = np.argsort(L, kind="stable")
        self.y = y[o].astype(np.float64)
        self.g = group[o]

    def auc(self, group_w):
        w = group_w[self.g]
        pos, neg = w * self.y, w * (1 - self.y)
        return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))


cands = [parse(s) for s in sys.argv[1:]]
names = [c[0] for c in cands]
out = {"candidates": sys.argv[1:], "per_year": {}, "bootstrap": {}, "pairs": {}, "covariate": {}, "disagreement": {}}

# 1. per year
print("\n1. Score per year (normal folds / forward folds; 2022 is the same)")
for c in cands:
    row = {}
    for tag in ("fold", "fwd"):
        for y in YEARS:
            va, L = predict(c, tag, y)
            if va is not None:
                s = Sorted(L.ravel(), Y[va].reshape(-1), np.zeros(L.size, np.int8))
                row[f"{tag}_{y}"] = s.auc(np.ones(1))
    out["per_year"][c[0]] = row
    f = [row.get(f"fold_{y}", np.nan) for y in YEARS]
    w = [row.get(f"fwd_{y}", np.nan) for y in YEARS]
    print(f"{c[0]:14s} normal " + " ".join(f"{x:.5f}" for x in f) + f" mean {np.mean(f):.5f} worst {np.min(f):.5f}"
          + " | forward " + " ".join(f"{x:.5f}" for x in w) + f" mean {np.mean(w):.5f} worst {np.min(w):.5f}", flush=True)

# 2. pseudo years
for tag in ("fold", "fwd"):
    ok = [c for c in cands if all(predict(c, tag, y)[0] is not None for y in YEARS)]
    if len(ok) < 2:
        continue
    sorted_ = {}
    case_w = {}
    for y in YEARS:
        va = predict(ok[0], tag, y)[0]
        month = np.repeat(start[va].month.to_numpy() - 1, Y.shape[1] * Y.shape[2]).astype(np.int8)
        for c in ok:
            va2, L = predict(c, tag, y)
            assert (va2 == va).all()
            sorted_[(c[0], y)] = Sorted(L.ravel(), Y[va].reshape(-1), month)
        case_w[y] = va
    rng = np.random.default_rng(0)
    res = np.zeros((B, len(ok)))
    for b in range(B):
        y = YEARS[rng.integers(len(YEARS))]
        mw = np.bincount(rng.integers(12, size=12), minlength=12).astype(np.float64)
        for j, c in enumerate(ok):
            res[b, j] = sorted_[(c[0], y)].auc(mw)
    best = res.argmax(1)
    print(f"\n2. Pseudo years, {B} draws, {'normal' if tag == 'fold' else 'forward'} folds")
    print(f"{'':14s} {'mean':>8s} {'sd':>8s} {'q05':>8s} {'P(best)':>8s}")
    for j, c in enumerate(ok):
        row = dict(mean=float(res[:, j].mean()), sd=float(res[:, j].std()), q05=float(np.quantile(res[:, j], 0.05)), p_best=float((best == j).mean()))
        out["bootstrap"].setdefault(tag, {})[c[0]] = row
        print(f"{c[0]:14s} {row['mean']:.5f} {row['sd']:.5f} {row['q05']:.5f} {row['p_best']:8.3f}")
    print("Pairs by E[max of the two]:")
    pairs = []
    for i, j in itertools.combinations(range(len(ok)), 2):
        m = np.maximum(res[:, i], res[:, j])
        pairs.append((float(m.mean()), float(np.quantile(m, 0.05)), ok[i][0], ok[j][0], float(np.mean(res[:, i] > res[:, j]))))
    for p in sorted(pairs, reverse=True)[:12]:
        print(f"  {p[2]:>14s} + {p[3]:14s} E[max] {p[0]:.5f} q05 {p[1]:.5f}  first beats second in {p[4]:.2f} of the draws")
    out["pairs"][tag] = pairs

# 3. covariate weights
T = D["T"]
V0 = T["VOL"][:, 0]
stats = np.column_stack([T["P"].mean(1), T["P"].std(1), T["P"].min(1), T["P"].max(1), np.log1p(np.maximum(T["P"].mean(1), 0)), T["INF"].sum(2).mean(1),
                         V0, T["WV"][:, 7], T["WV"][:, 0] - T["WV"][:, 7], np.sin(2 * np.pi * start.dayofyear.to_numpy() / 365.25),
                         np.cos(2 * np.pi * start.dayofyear.to_numpy() / 365.25)])
stats = np.nan_to_num((stats - stats.mean(0)) / (stats.std(0) + 1e-6))
pool = np.flatnonzero((start.year >= 2019) & (np.arange(len(start)) < n_tr))
print("\n3. Validation cases weighted to look like a test year (normal folds)")
for ty in (2023, 2024):
    test = np.flatnonzero((start.year == ty) & (np.arange(len(start)) >= n_tr))
    # season is in both sets, so what separates them is the level of prices, water and storage
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(np.vstack([stats[pool], stats[test]]), np.r_[np.zeros(len(pool)), np.ones(len(test))])
    odds = np.exp(clf.decision_function(stats[pool]))
    w = pd.Series(np.clip(odds / np.median(odds), 0.05, 20), index=pool)
    share = {str(y): round(float(w[start[pool].year == y].sum() / w.sum()), 3) for y in YEARS}
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    print(f"{ty}: weight per year {share}, effective cases {ess:.0f} of {len(pool)}")
    out["covariate"][str(ty)] = {"year_share": share, "effective_cases": ess, "scores": {}}
    for c in cands:
        va_all, L_all = [], []
        for y in YEARS:
            va, L = predict(c, "fold", y)
            va_all.append(va)
            L_all.append(L)
        va_all = np.concatenate(va_all)
        L_all = np.concatenate(L_all)
        keep = np.isin(va_all, pool)
        group = np.repeat(np.arange(keep.sum()), Y.shape[1] * Y.shape[2])
        s = Sorted(L_all[keep].ravel(), Y[va_all[keep]].reshape(-1), group)
        a = s.auc(w.loc[va_all[keep]].to_numpy(np.float64))
        out["covariate"][str(ty)]["scores"][c[0]] = a
        print(f"   {c[0]:14s} {a:.5f}", flush=True)

# 4. disagreement on the test years
subs = {}
for c in cands:
    f = glob.glob(str(ROOT / f"experiments/{c[0]}_*/artifacts/submission.csv"))
    if f:
        subs[c[0]] = pd.read_csv(f[0]).iloc[:, 1:].to_numpy(np.float32)
te = start[n_tr:].year.to_numpy()
print("\n4. Spearman between test predictions, 2023 / 2024")
for a, b in itertools.combinations(subs, 2):
    r = [float(spearmanr(subs[a][te == y].ravel()[::7], subs[b][te == y].ravel()[::7]).statistic) for y in (2023, 2024)]
    out["disagreement"][f"{a} {b}"] = r
    print(f"   {a:>14s} {b:14s} {r[0]:.5f} {r[1]:.5f}")

(ROOT / "experiments/ROBUSTNESS.json").write_text(json.dumps(out, indent=1))
