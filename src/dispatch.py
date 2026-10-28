"""A small linear program per case that imitates SHOP for the Totak -> Vinje -> Vinjevatn -> Tokke cascade.
No work at import time.

Variables per hour h: gT[h], gV[h] in [0, 1] (Tokke / Vinje output as a fraction of plant capacity) and spill s[h] >= 0
from Vinjevatn. Vinjevatn storage L[h] = V0 + sum_{k <= h} (inflow_k + aV gV_k - aT gT_k - s_k) must stay in
[0, max_vol], with aT, aV the plants' full-load discharge per hour (Mm3) from the turbine curves.
Objective: max sum_h (P_h - wv_Vinjevatn) pT gT_h + (P_h - wv_Totak) pV gV_h, i.e. each plant earns the price minus
the end water value of its own intake (Vaamarvatn has the Totak water value), and Vinjevatn's small storage couples
them: Vinje can only keep running when Tokke empties Vinjevatn.
With haukeli=True, Haukeli (intake Vatjern, outlet Vinjevatn) is a third plant gH[h] earning price minus the Vatjern
water value; Vatjern has no storage record, so only the Vinjevatn balance limits it, where it competes with Vinje.
"""
import numpy as np

from src.data import RES, INFLOW_COLS, H


def lp_cascade_parallel(T, S, max_vol, n_jobs=-1, chunk=128, haukeli=False):
    """lp_cascade over chunks of cases in parallel processes (about 0.3 s per case on one core)."""
    from joblib import Parallel, delayed
    n = len(T["P"])
    keys = ("P", "INF", "VOL", "WV")
    parts = Parallel(n_jobs=n_jobs)(delayed(lp_cascade)({k: T[k][i:i + chunk] for k in keys}, S, max_vol, haukeli)
                                    for i in range(0, n, chunk))
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(len(parts[0])))


def lp_cascade(T, S, max_vol, haukeli=False):
    """Returns gT, gV, level_frac (and gH with haukeli=True), each (n, 168) float32."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, vstack, tril

    plant = S.groupby("plant")
    pT, pV = plant["p_max"].sum()["Tokke"], plant["p_max"].sum()["Vinje"]
    aT = plant["q_max"].sum()["Tokke"] * 3600 / 1e6
    aV = plant["q_max"].sum()["Vinje"] * 3600 / 1e6
    pH, aH = plant["p_max"].sum()["Haukeli"], plant["q_max"].sum()["Haukeli"] * 3600 / 1e6
    nb = 4 if haukeli else 3                                       # variable blocks of length H
    vmax = max_vol["Vinjevatn"]
    iv = RES.index("Vinjevatn")
    n = len(T["P"])
    cum = tril(np.ones((H, H)), format="csr")                      # cumulative sum operator
    # L = V0 + cumsum(inflow) + cum @ (aV gV - aT gT - s);  0 <= L <= vmax
    blocks = [-aT * cum, aV * cum] + ([aH * cum] if haukeli else []) + [-cum]   # gT, gV, (gH), s
    A_flow = hstack(blocks)
    A_ub = vstack([A_flow, -A_flow]).tocsr()
    bounds = [(0, 1)] * ((nb - 1) * H) + [(0, None)] * H
    gT = np.zeros((n, H), np.float32)
    gV = np.zeros((n, H), np.float32)
    lev = np.zeros((n, H), np.float32)
    gH = np.zeros((n, H), np.float32)
    inflow = T["INF"][:, :, INFLOW_COLS.index("Vinjevatn")] * 3600 / 1e6
    for i in range(n):
        P = T["P"][i].astype(np.float64)
        wv_v, wv_t = T["WV"][i, 7, iv], T["WV"][i, 7, RES.index("Totak")]
        cH = [-(P - T["WV"][i, 7, RES.index("Vatjern")]) * pH] if haukeli else []
        c = np.concatenate([-(P - wv_v) * pT, -(P - wv_t) * pV] + cH + [np.full(H, 1e-3)])
        base = T["VOL"][i, 0, iv] + np.cumsum(inflow[i])
        b_ub = np.concatenate([vmax - base, base])
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if r.status != 0:                                          # infeasible start (e.g. storage above max): relax
            b_ub = np.concatenate([np.maximum(vmax - base, 0) + 0, np.maximum(base, 0)])
            r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if r.status == 0:
            x = r.x
            gT[i], gV[i] = x[:H], x[H:2 * H]
            inflow_h = aH * x[2 * H:3 * H] if haukeli else 0
            if haukeli:
                gH[i] = x[2 * H:3 * H]
            lev[i] = (base + cum @ (aV * x[H:2 * H] + inflow_h - aT * x[:H] - x[(nb - 1) * H:])) / vmax
        else:
            gT[i], gV[i], gH[i], lev[i] = np.nan, np.nan, np.nan, np.nan
    return (gT, gV, lev, gH) if haukeli else (gT, gV, lev)
