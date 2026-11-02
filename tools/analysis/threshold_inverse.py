"""Inverse optimisation: the price threshold that best separates ON from OFF per (case, unit), and which water values
explain it. Fit on 2015-2018, test on 2019-2022. Only labels of the training years are used for the fit.

    python tools/analysis/threshold_inverse.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, RES, INTAKE, OUTLET, plant_of
from src.train import micro_auc
from tools.run_exp import load_data
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); n, U, H = Y.shape
T = D["T"]; P = T["P"][:n].astype(np.float64); WV = T["WV"][:n]
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()

# which reservoirs share a water value?
we = WV[:, 7]
groups = {}
for j, r in enumerate(RES):
    for k, g in groups.items():
        if np.allclose(we[:, j], we[:, RES.index(g[0])]):
            g.append(r); break
    else:
        groups[r] = [r]
print("water value groups:", list(groups.values()))
G = list(groups)
Xwv = np.stack([we[:, RES.index(g)] for g in G], 1)


def best_threshold(p, y):
    """Price that minimises the errors of 'ON if price > tau'. Returns tau, error rate, censored flag."""
    o = np.argsort(p)
    ps, ys = p[o], y[o]
    # errors if tau sits between position k-1 and k: ON below (y=1 in [0,k)) + OFF above (y=0 in [k,H))
    on_below = np.concatenate([[0], np.cumsum(ys)])
    off_above = np.concatenate([np.cumsum((1 - ys)[::-1])[::-1], [0]])
    err = on_below + off_above
    k = int(np.argmin(err))
    if k == 0:
        return ps[0] - 1.0, err[k] / H, -1       # always ON: tau is only an upper bound
    if k == H:
        return ps[-1] + 1.0, err[k] / H, 1       # always OFF: tau is only a lower bound
    return 0.5 * (ps[k - 1] + ps[k]), err[k] / H, 0


tau = np.zeros((n, U)); err = np.zeros((n, U)); cens = np.zeros((n, U), int)
for i in range(n):
    for u in range(U):
        tau[i, u], err[i, u], cens[i, u] = best_threshold(P[i], Y[i, u])
print("\nunit: mean err of best weekly price threshold, share censored ON/OFF; R2 and coefficients of tau on end water values")
tr = yr <= 2018
rows = []
for u, g in enumerate(UNITS):
    ok = cens[:, u] == 0
    A = np.c_[Xwv, np.ones(n)]
    m = ok & tr
    b, *_ = np.linalg.lstsq(A[m], tau[m, u], rcond=None)
    r2 = lambda mask: 1 - ((tau[mask, u] - A[mask] @ b) ** 2).sum() / ((tau[mask, u] - tau[mask, u].mean()) ** 2).sum()
    pl = plant_of(g)
    # single threshold candidates
    wi = we[:, RES.index(INTAKE[pl])]
    scores = {}
    for nm, thr in (("P-wv_in", wi), ("P-fit", A @ b)):
        s = P - thr[:, None]
        scores[nm] = [micro_auc(Y[yr == y][:, u:u + 1], s[yr == y][None].transpose(1, 0, 2)) for y in (2019, 2020, 2021, 2022)]
    top = sorted(zip(G, b[:-1]), key=lambda t: -abs(t[1]))[:4]
    print(f"{g:15s} err {err[:, u].mean():.3f} cens on {np.mean(cens[:, u] == -1):.2f} off {np.mean(cens[:, u] == 1):.2f} | R2 train {r2(m):.3f} test {r2(ok & ~tr):.3f} | "
          f"intake {INTAKE[pl]}, outlet {OUTLET[pl]} | " + " ".join(f"{a}:{c:+.2f}" for a, c in top) + f" c:{b[-1]:+.1f}")
    print(f"{'':15s} AUC 2019-22 P-wv_in {np.round(scores['P-wv_in'], 3).tolist()}  P-fit {np.round(scores['P-fit'], 3).tolist()}")
np.savez_compressed(ROOT / "cache" / "tau_inverse.npz", tau=tau, err=err, cens=cens)
