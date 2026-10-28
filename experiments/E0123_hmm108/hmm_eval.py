"""E0123: two-state HMM smoothing (forward-backward) of E0108 OOF predictions, per unit and case.
Emission: the model probability p_t is treated as P(on | x_t); likelihood ratio p_t / (1 - p_t) divided by the prior odds.
Transition: per-unit hourly switch probability r_u, estimated from the labels of the fold's training years only.
Output: posterior P(on) mixed with the raw prediction in logit space with weight alpha (grid, chosen leave-one-year-out)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from pathlib import Path
from tools.run_exp import load_data
from src.data import UNITS, H
from src.train import micro_auc

D = load_data(Path('data')); Y = D['Y'].reshape(len(D['Y']), len(UNITS), H)
o = pd.read_parquet('experiments/E0108_blend_103_106/artifacts/oof.parquet'); rn = o['Run No'].to_numpy()
P = np.clip(o.drop(columns='Run No').to_numpy().reshape(len(o), len(UNITS), H), 1e-5, 1 - 1e-5)
years_all = D['train_cases']['starttime'].dt.year.to_numpy()
yrs = years_all[rn - 1]; y = Y[rn - 1]

def switch_rate(train_years):
    m = np.isin(years_all, train_years); L = Y[m]
    return np.clip(np.abs(np.diff(L, axis=2)).mean((0, 2)), 1e-4, 0.5), L.mean((0, 2))

def forward_backward(p, r, prior):
    # p (n, H) evidence probabilities, r scalar switch prob, prior scalar P(on)
    e1 = p / prior; e0 = (1 - p) / (1 - prior)                 # scaled likelihoods
    n = len(p); a = np.zeros((n, H, 2)); b = np.ones((n, H, 2))
    a[:, 0] = np.stack([(1 - prior) * e0[:, 0], prior * e1[:, 0]], -1); a[:, 0] /= a[:, 0].sum(-1, keepdims=True)
    for t in range(1, H):
        s0 = a[:, t - 1, 0] * (1 - r) + a[:, t - 1, 1] * r
        s1 = a[:, t - 1, 1] * (1 - r) + a[:, t - 1, 0] * r
        a[:, t] = np.stack([s0 * e0[:, t], s1 * e1[:, t]], -1); a[:, t] /= a[:, t].sum(-1, keepdims=True)
    for t in range(H - 2, -1, -1):
        n0 = b[:, t + 1, 0] * e0[:, t + 1]; n1 = b[:, t + 1, 1] * e1[:, t + 1]
        b[:, t] = np.stack([(1 - r) * n0 + r * n1, r * n0 + (1 - r) * n1], -1); b[:, t] /= b[:, t].sum(-1, keepdims=True)
    post = a * b
    return post[..., 1] / post.sum(-1)

lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
alphas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
res = {}
for yr in (2019, 2020, 2021):
    tr_years = [t for t in range(2015, 2023) if t not in (yr, 2022)]          # same exclusion as the dev folds
    r, prior = switch_rate(tr_years)
    m = yrs == yr; pp = P[m]
    post = np.stack([forward_backward(pp[:, u], r[u], prior[u]) for u in range(len(UNITS))], 1)
    res[yr] = {a: micro_auc(y[m], 1 / (1 + np.exp(-((1 - a) * lg(pp) + a * lg(post))))) for a in alphas}
    print(yr, {a: round(v, 5) for a, v in res[yr].items()}, flush=True)
# honest choice of alpha: leave one year out
lofo = {yr: max(alphas, key=lambda a: sum(res[o][a] for o in res if o != yr)) for yr in res}
cv = np.mean([res[yr][lofo[yr]] for yr in res]); base = np.mean([res[yr][0.0] for yr in res])
print('LOFO alpha', lofo, 'cv', round(cv, 5), 'base', round(base, 5), 'gain', round(cv - base, 5))
json.dump({'per_year_alpha': {str(k): {str(a): v for a, v in d.items()} for k, d in res.items()},
           'lofo_alpha': {str(k): v for k, v in lofo.items()}, 'cv_mean': cv, 'base_cv_mean': base},
          open('experiments/E0123_hmm108/hmm_result.json', 'w'), indent=1)
