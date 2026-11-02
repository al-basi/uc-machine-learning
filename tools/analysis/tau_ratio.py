"""Does the price threshold scale with the water value? tau / wv per unit by water value size and head; a plant with
head losses and part load efficiency should need a higher price than the intake water value, more so for the later
units of a plant. Years up to 2018 only.

    python tools/analysis/tau_ratio.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, RES, INTAKE, plant_of
from src.shop_milp import System
from tools.run_exp import load_data

D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); n, U, H = Y.shape
T = D["T"]; P = T["P"][:n].astype(float); WV = T["WV"][:n, 7]; VOL = T["VOL"][:n, 0]
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
z = np.load(ROOT / "cache/tau_inverse.npz")
print(list(z.keys()))
tau, err, cens = z["tau"], z["err"], z["cens"]
S = System(D["topology"])
heads = np.zeros((n, len(S.plants)))
for i in range(n):
    V0 = {r: float(VOL[i, RES.index(r)]) for r in RES}
    for k, p in enumerate(S.plants):
        src = S.plant_src[p][0]
        r_in = src if S.kind[src] == "reservoir" else S.up[src][0]
        dst = S.plant_dst[p]
        h_out = S.plant[p]["outlet_line"]
        if dst is not None and S.kind[dst] == "reservoir":
            h_out = max(h_out, S.level(dst, V0[dst]))
        heads[i, k] = S.level(r_in, V0[r_in]) - h_out
print("unit: slope of tau on wv_in (through bins), median tau-wv in wv bins, corr(log ratio, log head), share ok")
keep = yr <= 2018
for u, g in enumerate(UNITS):
    pl = plant_of(g)
    w = WV[:, RES.index(INTAKE[pl])]
    h = heads[:, S.plants.index(pl)]
    ok = keep & (cens[:, u] == 0) & (err[:, u] < 0.06) & (w > 3)
    if ok.sum() < 30:
        print(f"{g:14s} few {ok.sum()}"); continue
    qs = np.quantile(w[ok], [0, .25, .5, .75, 1])
    parts = []
    for a, b in zip(qs[:-1], qs[1:]):
        m = ok & (w >= a) & (w <= b)
        parts.append(f"wv{np.median(w[m]):5.1f}:{np.median(tau[m, u]) / np.median(w[m]):.3f}")
    slope, icpt = np.polyfit(w[ok], tau[ok, u], 1)
    r = np.log(np.clip(tau[ok, u], 1, None) / w[ok])
    print(f"{g:14s} n{ok.sum():5d} slope {slope:.3f} icpt {icpt:6.2f} | " + " ".join(parts) +
          f" | corr head {np.corrcoef(r, np.log(h[ok]))[0, 1]:+.2f} head {np.median(h[ok]):.0f} sd {h[ok].std():.0f}")
