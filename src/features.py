"""Feature groups for (case, unit, hour) rows. No work at import time.

Every group function takes the case tensors T (see src/data.py) and the static unit table S and
returns a list of (name, array) with arrays broadcastable to (n_cases, n_units, 168).
Row order of the final matrix is case-major, then unit, then hour, which matches the column order
of sample_submission.csv after reshaping to (n_cases, n_units * 168).

Groups that read storage after the case start day are listed in FUTURE_VOLUME_GROUPS
(uses_future_volume = true).
"""
import numpy as np
import pandas as pd

from src.data import UNITS, RES, INFLOW_COLS, MINF_COLS, MINV_COLS, H, INTAKE, OUTLET, plant_of

FUTURE_VOLUME_GROUPS = {"volume_future", "rel_wk"}
MAX_VOL = {}  # filled by unit_static from the topology
TOPO = {}     # the topology itself (for the MILP group), filled by unit_static


def unit_static(topology):
    gen = topology["model"]["generator"]
    res = topology["model"]["reservoir"]
    MAX_VOL.update({r: float(res[r]["max_vol"]) for r in RES})
    TOPO.clear()
    TOPO.update(topology)
    S = pd.DataFrame(index=UNITS)
    S["unit_id"] = np.arange(len(UNITS))
    S["plant"] = [plant_of(u) for u in UNITS]
    S["in_idx"] = [RES.index(INTAKE[plant_of(u)]) for u in UNITS]
    S["out_idx"] = [RES.index(OUTLET[plant_of(u)]) if OUTLET[plant_of(u)] else -1 for u in UNITS]
    S["p_min"] = [gen[u]["p_min"] for u in UNITS]
    S["p_max"] = [gen[u]["p_max"] for u in UNITS]
    S["start_cost"] = [gen[u]["startcost_const"] for u in UNITS]
    S["in_max_vol"] = [res[INTAKE[plant_of(u)]]["max_vol"] for u in UNITS]
    S["out_max_vol"] = [res[OUTLET[plant_of(u)]]["max_vol"] if OUTLET[plant_of(u)] else np.nan for u in UNITS]
    # rank of the unit inside its plant (Tokke G1 G3 G4 G2 and Vinje G1 G2 G3 start in this order)
    order = {"Tokke_G1": 0, "Tokke_G3": 1, "Tokke_G4": 2, "Tokke_G2": 3, "Vinje_G1": 0, "Vinje_G2": 1, "Vinje_G3": 2}
    S["unit_order"] = [order.get(u, 0) for u in UNITS]
    S["n_units_plant"] = S.groupby("plant")["plant"].transform("size")
    # maximum discharge (m3/s): last point of the unit's turbine efficiency curves; plant total for the water budget
    S["q_max"] = [max(c["x"][-1] for c in gen[u]["turb_eff_curves"]) for u in UNITS]
    S["plant_q_max"] = S.groupby("plant")["q_max"].transform("sum")
    return S


def _u(x):
    """(n, U) -> (n, U, 1)"""
    return x[:, :, None]


def _c(x):
    """(n,) -> (n, 1, 1)"""
    return x[:, None, None]


def _h(x):
    """(n, 168) -> (n, 1, 168)"""
    return x[:, None, :]


def _rank_last(x):
    return x.argsort(-1).argsort(-1).astype(np.float32) / (x.shape[-1] - 1)


def g_base(T, S):
    n = len(T["P"])
    P = T["P"]
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    wv_s, wv_e = T["WV"][:, 0, :], T["WV"][:, 7, :]
    wve_in = wv_e[:, in_idx]
    wvs_in = wv_s[:, in_idx]
    vol_in = T["VOL"][:, 0, in_idx] / S["in_max_vol"].to_numpy()[None, :]
    inf_in = T["INF"][:, :, [INFLOW_COLS.index(RES[i]) for i in in_idx]]  # (n, 168, U)
    start = pd.DatetimeIndex(T["start"])
    hours = np.arange(H)
    pmean, pstd = P.mean(1), P.std(1) + 1e-3
    return [
        ("unit_id", np.broadcast_to(S["unit_id"].to_numpy()[None, :, None], (n, len(UNITS), H))),
        ("t", np.broadcast_to(hours[None, None, :], (n, 1, H))),
        ("hod", np.broadcast_to((hours % 24)[None, None, :], (n, 1, H))),
        ("dow", _h(((start.dayofweek.to_numpy()[:, None] * 24 + hours[None, :]) // 24) % 7)),
        ("doy", _c(start.dayofyear.to_numpy())),
        ("price", _h(P)),
        ("wve_in", _u(wve_in)),
        ("wvs_in", _u(wvs_in)),
        ("p_minus_wve", _h(P) - _u(wve_in)),
        ("p_div_wve", _h(P) / np.maximum(_u(wve_in), 0.5)),
        ("p_minus_wvs", _h(P) - _u(wvs_in)),
        ("p_rank_wk", _h(_rank_last(P))),
        ("p_z_wk", _h((P - pmean[:, None]) / pstd[:, None])),
        ("p_mean_wk", _c(pmean)),
        ("p_std_wk", _c(pstd)),
        ("vol_in_frac", _u(vol_in)),
        ("inflow_in", inf_in.transpose(0, 2, 1)),
        ("inflow_in_wk", _u(inf_in.mean(1))),
    ]


# reservoirs with identical water value series (checked on the data); one representative each
WV_GROUPS = ["Kjelavatn", "Foersvatn", "Totak", "Botnedalsvatn", "Songavatn", "Vatjern", "Vinjevatn", "Bandak",
             "Byrtevatn"]
# reservoirs with real storage records (Hyljelihyl and Vatjern are fixed at 50 %)
VOL_RES = [r for r in RES if r not in ("Hyljelihyl", "Vatjern")]


def g_wv_all(T, S):
    """Price against the end water value of every water value group, plus start-to-end trend."""
    P = T["P"]
    out = []
    for r in WV_GROUPS:
        i = RES.index(r)
        we, ws = T["WV"][:, 7, i], T["WV"][:, 0, i]
        out += [(f"pmwv_{r}", _h(P - we[:, None])), (f"wve_{r}", _c(we)), (f"wvtrend_{r}", _c(ws - we))]
    return out


def g_vol_all(T, S, res_cfg=None):
    """Start storage of every reservoir as a fraction of max volume (start of case only)."""
    return [(f"vol0_{r}", _c(T["VOL"][:, 0, RES.index(r)] / MAX_VOL[r])) for r in VOL_RES]


def g_inflow_all(T, S):
    """Mean inflow over the week for every reservoir and the river."""
    return [(f"infwk_{c}", _c(T["INF"][:, :, j].mean(1))) for j, c in enumerate(INFLOW_COLS)]


def g_inflow_hr(T, S):
    """Hourly inflow of every reservoir and the river relative to its weekly mean (when in the week the water comes)."""
    I = T["INF"]
    rel = I / np.maximum(I.mean(1, keepdims=True), 1e-3)
    return [(f"infhr_{c}", _h(np.clip(rel[:, :, j], 0, 20).astype(np.float32))) for j, c in enumerate(INFLOW_COLS)]


def _runs(A, M):
    """A: bool (R, H) state, M: float (R, H) margin. For every hour returns length of the run of equal
    state containing it, the sum of M over that run, and the position inside the run (0..1)."""
    R = A.shape[0]
    change = np.ones_like(A, dtype=bool)
    change[:, 1:] = A[:, 1:] != A[:, :-1]
    rid = np.cumsum(change, axis=1) - 1 + (np.arange(R) * H)[:, None]
    rid = rid.ravel()
    cnt = np.bincount(rid, minlength=R * H)
    msum = np.bincount(rid, weights=M.ravel().astype(np.float64), minlength=R * H)
    first = np.full(R * H, H, dtype=np.int64)
    tt = np.tile(np.arange(H), R)
    np.minimum.at(first, rid, tt)
    length = cnt[rid].reshape(R, H)
    pos = (tt - first[rid]).reshape(R, H) / np.maximum(length - 1, 1)
    return length.astype(np.float32), msum[rid].reshape(R, H).astype(np.float32), pos.astype(np.float32)


def _roll_sum(M, w):
    """Centered rolling sum over w hours along the last axis (truncated at the horizon edges)."""
    c = np.concatenate([np.zeros(M.shape[:-1] + (1,), M.dtype), np.cumsum(M, -1)], -1)
    lo = np.clip(np.arange(H) - w // 2, 0, H)
    hi = np.clip(np.arange(H) + (w - w // 2), 0, H)
    return c[..., hi] - c[..., lo]


def _econ_for(P, wv, S, tag):
    """Features of the margin price - wv for thresholds wv (n, U)."""
    return _econ_from_margin(P, P[:, None, :] - wv[:, :, None], S, tag)


def _econ_from_margin(P, M, S, tag):
    """Run / rolling / daily features of an hourly margin M (n, U, H)."""
    n, U = M.shape[:2]
    A = M > 0
    length, msum, pos = _runs(A.reshape(n * U, H), M.reshape(n * U, H))
    pmax = S["p_max"].to_numpy()[None, :, None]
    sc = S["start_cost"].to_numpy()[None, :, None]
    out = [
        (f"{tag}_frac_above_wk", A.mean(-1, keepdims=True)),
        (f"{tag}_run_len", length.reshape(n, U, H)),
        (f"{tag}_run_msum", msum.reshape(n, U, H)),
        (f"{tag}_run_pos", pos.reshape(n, U, H)),
        (f"{tag}_run_value", msum.reshape(n, U, H) * pmax / sc),
        (f"{tag}_m_z", M / (P.std(1)[:, None, None] + 1e-3)),
    ]
    for w in (3, 7, 13, 25):
        out.append((f"{tag}_roll{w}", _roll_sum(M, w) / w))
    day = M.reshape(n, U, 7, 24)
    out.append((f"{tag}_day_mean", np.repeat(day.mean(-1), 24, axis=-1)))
    out.append((f"{tag}_day_max", np.repeat(day.max(-1), 24, axis=-1)))
    out.append((f"{tag}_day_frac_above", np.repeat((day > 0).mean(-1), 24, axis=-1)))
    return out


def g_econ(T, S):
    """Start/stop economics against the intake and the outlet end water value of each unit."""
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    wve = T["WV"][:, 7, :]
    wv_in = wve[:, in_idx]
    wv_out = np.where(out_idx[None, :] >= 0, wve[:, np.maximum(out_idx, 0)], 0.0).astype(np.float32)
    return _econ_for(T["P"], wv_in, S, "in") + _econ_for(T["P"], wv_out, S, "out") + [
        ("wve_out", _u(wv_out)), ("p_minus_wve_out", _h(T["P"]) - _u(wv_out)), ("wv_in_minus_out", _u(wv_in - wv_out))]


def g_constraints(T, S):
    """Hourly min flow / min volume constraints, the r_Vest_Vassdraget min-flow deficit against its own inflow,
    and start storage headroom above the min volume (fraction of max volume)."""
    out = []
    for j, c in enumerate(MINF_COLS):
        out.append((f"minf_{c}", _h(T["MINF"][:, :, j])))
    rv = T["MINF"][:, :, MINF_COLS.index("r_Vest_Vassdraget")] - T["INF"][:, :, INFLOW_COLS.index("r_Vest_Vassdraget")]
    out.append(("rvest_deficit", _h(rv)))
    out.append(("rvest_deficit_wk", _c(rv.mean(1))))
    for j, c in enumerate(MINV_COLS):
        mv = T["MINV"][:, :, j]
        out.append((f"minv_{c}", _h(mv / MAX_VOL[c])))
        out.append((f"minv_headroom_{c}", _h((T["VOL"][:, 0, RES.index(c)][:, None] - mv) / MAX_VOL[c])))
    return out


def g_volume_future(T, S):
    """uses_future_volume = true. Realised storage inside the week (start of each day d..d+7) for the intake
    and outlet reservoir of each unit: storage at the start of the hour's day, implied daily outflow
    (storage drop + inflow of that day, Mm3), the week's storage change, and the price rank within the day."""
    n = len(T["P"])
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    inf_day = T["INF"].reshape(n, 7, 24, -1).sum(2) * 3600 / 1e6               # (n, 7, 18) Mm3 per day
    res_inf = inf_day[:, :, [INFLOW_COLS.index(r) for r in RES]]                # (n, 7, 17)
    outflow = T["VOL"][:, :-1, :] - T["VOL"][:, 1:, :] + res_inf               # (n, 7, 17)
    maxv = np.array([MAX_VOL[r] for r in RES], np.float32)
    out = []
    for tag, idx in (("in", in_idx), ("out", np.maximum(out_idx, 0))):
        valid = (np.ones(len(idx)) if tag == "in" else (out_idx >= 0)).astype(np.float32)[None, :, None]
        vol_day = (T["VOL"][:, :7, idx] / maxv[idx]).transpose(0, 2, 1)       # (n, U, 7)
        of = outflow[:, :, idx].transpose(0, 2, 1)                             # (n, U, 7)
        dv = ((T["VOL"][:, 7, idx] - T["VOL"][:, 0, idx]) / maxv[idx])[:, :, None]
        out += [(f"fv_{tag}_vol_day", np.repeat(vol_day, 24, -1) * valid),
                (f"fv_{tag}_outflow_day", np.repeat(of, 24, -1) * valid),
                (f"fv_{tag}_outflow_wk", of.mean(-1, keepdims=True) * valid),
                (f"fv_{tag}_dvol_wk", dv * valid)]
    return out


def g_price_shape(T, S):
    """Shape of the weekly price curve (regime invariant: ranks, z-scores, differences)."""
    P = T["P"]
    n = len(P)
    day = P.reshape(n, 7, 24)
    sd = P.std(1, keepdims=True) + 1e-3
    out = [("p_rank_day", _h(_rank_last(day).reshape(n, H))),
           ("p_z_day", _h(((day - day.mean(-1, keepdims=True)) / (day.std(-1, keepdims=True) + 1e-3)).reshape(n, H))),
           ("p_day_mean_rel", _h(np.repeat((day.mean(-1) - P.mean(1, keepdims=True)) / sd, 24, -1))),
           ("p_diff_prev", _h(np.diff(P, axis=1, prepend=P[:, :1]) / sd)),
           ("p_diff_next", _h(np.diff(P, axis=1, append=P[:, -1:]) / sd))]
    for w in (5, 11, 25):
        out.append((f"p_roll{w}_rel", _h((_roll_sum(P, w) / w - P) / sd)))
    # rank of the hour among the remaining hours of the horizon (end effect)
    rem = np.array([(P[:, t:] < P[:, t:t + 1]).mean(1) for t in range(H)]).T
    out.append(("p_rank_remaining", _h(rem.astype(np.float32))))
    return out


def g_prehist(T, S):
    """Prices of the 24 hours before the case start against the unit's start water values (intake, outlet).
    Proxy for the initial unit status SHOP inherits from the previous day. Past data only (NaN for the first case)."""
    pp = T["PPREV"]                                                    # (n, 24)
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    ws = T["WV"][:, 0, :]
    out = []
    for tag, idx, valid in (("in", in_idx, None), ("out", np.maximum(out_idx, 0), out_idx >= 0)):
        wv = ws[:, idx]
        if valid is not None:
            wv = np.where(valid[None, :], wv, 0.0)
        M = pp[:, None, :] - wv[:, :, None]                           # (n, U, 24)
        A = M > 0
        # hours in a row with the same sign right before the start
        last = A[:, :, -1]
        same = (A == last[:, :, None])
        run = np.argmin(same[:, :, ::-1], axis=-1).astype(np.float32)
        run[same.all(-1)] = 24
        out += [(f"pre_{tag}_last_margin", _u(M[:, :, -1])), (f"pre_{tag}_mean_margin", _u(M.mean(-1))),
                (f"pre_{tag}_frac_above", _u(A.mean(-1))), (f"pre_{tag}_last_above", _u(last.astype(np.float32))),
                (f"pre_{tag}_run", _u(run))]
    return out


def _wv_in_out(T, S):
    """End water values of each unit's intake and outlet (outlet = intake for Hogga, which discharges to the sea)."""
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    wve = T["WV"][:, 7, :]
    wv_in = wve[:, in_idx]
    wv_out = np.where(out_idx[None, :] >= 0, wve[:, np.maximum(out_idx, 0)], wv_in).astype(np.float32)
    return wv_in, wv_out


def g_mix(T, S):
    """Margins over thresholds between the intake and outlet end water value, (1 - a) wv_in + a wv_out.
    Single-feature AUC: Vinje 0.76 at a = 0 (intake), 0.88 at a = 1 (outlet), 0.96 at a = 0.6; Haukeli best at 0.3.
    Fixed grid of a, no fitting on labels."""
    wv_in, wv_out = _wv_in_out(T, S)
    return [(f"mix{int(a * 100)}_m", T["P"][:, None, :] - ((1 - a) * wv_in + a * wv_out)[:, :, None])
            for a in (0.2, 0.4, 0.6, 0.8)]


def g_mix_econ(T, S):
    """Run / rolling / daily margin features (as in econ) over the a = 0.6 intake-outlet mix threshold."""
    wv_in, wv_out = _wv_in_out(T, S)
    return _econ_for(T["P"], 0.4 * wv_in + 0.6 * wv_out, S, "mix60")


def _wv_end(T, r):
    return T["WV"][:, 7, RES.index(r)]


def g_sys(T, S):
    """Margins over mixed thresholds of the Tokke-Vinje system, the same for every unit: Vinjevatn is tiny (9.4 Mm3),
    so Tokke and Vinje follow a mix of the Totak (upstream) and Vinjevatn water values, Haukeli a mix of Vatjern and
    Vinjevatn. Single-feature AUC (2015-2018 only): Tokke_G1 0.930 at 0.35 Totak + 0.65 Vinjevatn vs 0.872 intake."""
    to, vi, va = _wv_end(T, "Totak"), _wv_end(T, "Vinjevatn"), _wv_end(T, "Vatjern")
    P = T["P"]
    out = [(f"sys_tv{int(a * 100)}_m", _h(P - ((1 - a) * to + a * vi)[:, None])) for a in (0.5, 0.65, 0.8)]
    out.append(("sys_hv50_m", _h(P - (0.5 * va + 0.5 * vi)[:, None])))
    return out


def g_sys_econ(T, S):
    """Run / rolling / daily margin features (as in econ) over 0.35 Totak + 0.65 Vinjevatn, for every unit."""
    thr = 0.35 * _wv_end(T, "Totak") + 0.65 * _wv_end(T, "Vinjevatn")
    return _econ_for(T["P"], np.repeat(thr[:, None], len(UNITS), 1), S, "sys")


def g_sys_econ_hv(T, S):
    """Run / rolling / daily margin features over 0.5 Vatjern + 0.5 Vinjevatn (Haukeli's system threshold)."""
    thr = 0.5 * _wv_end(T, "Vatjern") + 0.5 * _wv_end(T, "Vinjevatn")
    return _econ_for(T["P"], np.repeat(thr[:, None], len(UNITS), 1), S, "syshv")


def g_sys_hogga(T, S):
    """Hogga's cascade threshold 0.6 Bandak + 0.2 Vinjevatn + 0.2 Totak (Bandak is fed by Tokke): single-feature AUC
    0.890 vs 0.863 for Bandak alone on 2015-2018. Margin plus econ features over it, for every unit."""
    thr = 0.6 * _wv_end(T, "Bandak") + 0.2 * _wv_end(T, "Vinjevatn") + 0.2 * _wv_end(T, "Totak")
    return [("syshg_m", _h(T["P"] - thr[:, None]))] + _econ_for(T["P"], np.repeat(thr[:, None], len(UNITS), 1), S, "syshg")


def g_wkdist(T, S):
    """Weekly distribution of the margin over the unit's thresholds (intake, outlet, intake-outlet mix a = 0.6, and the
    Totak-Vinjevatn system threshold): quantiles 10/25/50/75/90 % of price - threshold over the 168 hours. Case-unit
    level; aimed at the weekly number of ON hours, the largest remaining error."""
    wv_in, wv_out = _wv_in_out(T, S)
    sys_thr = 0.35 * _wv_end(T, "Totak") + 0.65 * _wv_end(T, "Vinjevatn")
    P = T["P"]
    out = []
    for tag, thr in (("in", wv_in), ("out", wv_out), ("mix60", 0.4 * wv_in + 0.6 * wv_out)):
        q = np.quantile(P[:, None, :] - thr[:, :, None], [0.1, 0.25, 0.5, 0.75, 0.9], axis=-1)   # (5, n, U)
        out += [(f"wk_{tag}_q{int(qq * 100)}", _u(q[k])) for k, qq in enumerate((0.1, 0.25, 0.5, 0.75, 0.9))]
    q = np.quantile(P - sys_thr[:, None], [0.1, 0.25, 0.5, 0.75, 0.9], axis=-1)                  # (5, n)
    out += [(f"wk_sys_q{int(qq * 100)}", _c(q[k])) for k, qq in enumerate((0.1, 0.25, 0.5, 0.75, 0.9))]
    return out


def g_budget(T, S):
    """Water budget of the intake reservoir: hours the whole plant could run at full discharge on the start storage
    above the min volume (Totak, Byrtevatn, Staavatn) plus the week's local inflow, and its ratio to the number of hours
    the price beats the intake threshold. Binding for Kjela / Vesle Kjela / Byrte in 6-16 % of weeks."""
    in_idx = S["in_idx"].to_numpy()
    V0 = T["VOL"][:, 0, :][:, in_idx]                                              # (n, U) Mm3
    vmin = np.zeros_like(V0)
    for j, c in enumerate(MINV_COLS):
        hit = in_idx == RES.index(c)
        if hit.any():
            vmin[:, hit] = T["MINV"][:, 0, j][:, None]
    inflow = (T["INF"].sum(1) * 3600 / 1e6)[:, [INFLOW_COLS.index(RES[i]) for i in in_idx]]   # (n, U) Mm3 / week
    q = S["plant_q_max"].to_numpy()[None, :] * 3600 / 1e6                          # Mm3 per hour
    cap = np.clip((np.maximum(V0 - vmin, 0) + inflow) / q, 0, 1000)
    wv_in, _ = _wv_in_out(T, S)
    n_above = (T["P"][:, None, :] > wv_in[:, :, None]).sum(-1)
    return [("budget_hours", _u(cap)), ("budget_ratio", _u(np.clip(cap / np.maximum(n_above, 1), 0, 50))),
            ("budget_minus_above", _u(np.clip(cap - n_above, -200, 1000)))]


def g_spill(T, S):
    """Spill pressure (the upper side of g_budget). Per unit: hours the whole plant must run at full discharge this week
    so that the intake does not overflow, (start storage + the week's local inflow - max volume) / discharge, negative
    = slack; and the hours it can discharge into its outlet before that overflows. Per case, for every reservoir with a
    storage record: (start storage + week inflow - max volume) / max volume. Reservoirs fixed at 50 % (Hyljelihyl,
    Vatjern) and the sea outlet of Hogga give NaN."""
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    V0 = T["VOL"][:, 0, :]
    W = T["INF"].sum(1) * 3600 / 1e6                                               # (n, inflow cols) Mm3 / week
    w_res = W[:, [INFLOW_COLS.index(r) for r in RES]]
    vmax = np.array([MAX_VOL.get(r, np.nan) for r in RES])
    excess = V0 + w_res - vmax[None, :]                                            # (n, R) Mm3
    q = S["plant_q_max"].to_numpy()[None, :] * 3600 / 1e6                          # Mm3 per hour
    real = np.array([r in VOL_RES for r in RES])
    must = np.where(real[in_idx][None, :], np.clip(excess[:, in_idx] / q, -1000, 1000), np.nan)
    ok_out = (out_idx >= 0) & real[np.maximum(out_idx, 0)]
    room = np.where(ok_out[None, :], np.clip(-excess[:, np.maximum(out_idx, 0)] / q, -1000, 1000), np.nan)
    out = [("spill_must_hours", _u(must.astype(np.float32))), ("spill_must_frac", _u((must / H).astype(np.float32))),
           ("spill_out_room_hours", _u(room.astype(np.float32)))]
    out += [(f"spill_{r}", _c(np.clip(excess[:, RES.index(r)] / MAX_VOL[r], -1, 2).astype(np.float32)))
            for r in VOL_RES]
    return out


def g_lp(T, S):
    """Dispatch of a small LP per case for the Totak -> Vinje -> Vinjevatn -> Tokke cascade (src/dispatch.py):
    Tokke and Vinje output fractions, Vinjevatn level, and the unit's own plant output (0 for other plants)."""
    from src.dispatch import lp_cascade_parallel
    gT, gV, lev = lp_cascade_parallel(T, S, MAX_VOL)
    plant = S["plant"].to_numpy()
    own = np.where((plant == "Tokke")[None, :, None], gT[:, None, :], np.where((plant == "Vinje")[None, :, None],
                                                                               gV[:, None, :], 0.0))
    return [("lp_tokke", _h(gT)), ("lp_vinje", _h(gV)), ("lp_vinjevatn_level", _h(lev)), ("lp_own", own),
            ("lp_tokke_wk", _c(gT.mean(1))), ("lp_vinje_wk", _c(gV.mean(1)))]


def g_lp_hk(T, S):
    """As g_lp with Haukeli in the LP (it discharges into Vinjevatn and competes with Vinje for its room): Tokke, Vinje
    and Haukeli output fractions, Vinjevatn level, the unit's own plant output, and weekly means."""
    from src.dispatch import lp_cascade_parallel
    gT, gV, lev, gH = lp_cascade_parallel(T, S, MAX_VOL, haukeli=True)
    plant = S["plant"].to_numpy()[None, :, None]
    own = np.where(plant == "Tokke", gT[:, None, :], np.where(plant == "Vinje", gV[:, None, :],
                                                             np.where(plant == "Haukeli", gH[:, None, :], 0.0)))
    return [("lph_tokke", _h(gT)), ("lph_vinje", _h(gV)), ("lph_haukeli", _h(gH)), ("lph_vinjevatn_level", _h(lev)),
            ("lph_own", own.astype(np.float32)), ("lph_tokke_wk", _c(gT.mean(1))), ("lph_vinje_wk", _c(gV.mean(1))),
            ("lph_haukeli_wk", _c(gH.mean(1)))]


MILP_CACHE = "cache/milp_v1.npz"   # MILP results keyed by case start times (src/shop_milp.py takes ~8 s per case)


def milp_schedule(T):
    """u, pfrac (n, U, H) of the full-system MILP for every case of T; read from MILP_CACHE when it holds exactly
    these case starts, else solved here (all cores) and written to the cache."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    if os.path.exists(MILP_CACHE):
        z = np.load(MILP_CACHE)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["u"], z["pf"]
    u, pf, st = solve_cases(TOPO, T, np.arange(len(key)))
    os.makedirs(os.path.dirname(MILP_CACHE), exist_ok=True)
    tmp = MILP_CACHE + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, u=u, pf=pf, status=st)
    os.replace(tmp, MILP_CACHE)
    return u, pf


def g_milp(T, S):
    """Schedule of the full-system unit commitment MILP (src/shop_milp.py): unit on / off, power fraction, share of
    the plant's units on, the unit's weekly on fraction and a centred 5 h mean of on / off. Inputs of the case only."""
    u, pf = milp_schedule(T)
    plant = S["plant"].to_numpy()
    pfrac = np.empty_like(u)
    for p in np.unique(plant):
        m = plant == p
        pfrac[:, m] = u[:, m].mean(1, keepdims=True)
    return [("milp_u", u), ("milp_pf", pf), ("milp_plant_frac", pfrac), ("milp_u_wk", u.mean(-1, keepdims=True)),
            ("milp_u_roll5", _roll_sum(u, 5) / 5)]


LPM_CACHE = "cache/lpm_v1.npz"


def lp_margin(T):
    """Effective margin (n, U, H) from the LP relaxation of the MILP (shadow values of water), cached like the MILP."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    if os.path.exists(LPM_CACHE):
        z = np.load(LPM_CACHE)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["m"], z["pf"]
    m, pf, st = solve_cases(TOPO, T, np.arange(len(key)), lp=True)
    os.makedirs(os.path.dirname(LPM_CACHE), exist_ok=True)
    tmp = LPM_CACHE + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, m=m, pf=pf, status=st)
    os.replace(tmp, LPM_CACHE)
    return m, pf


def g_lpm(T, S):
    """Effective margin from the full-system LP: price - intake water value - (shadow value of water in the intake -
    in the outlet) per MWh, the LP power fraction, the margin over the week's price std, and the econ block (runs,
    rolling and daily statistics) over this margin."""
    m, pf = lp_margin(T)
    P = T["P"]
    out = [("lpm_m", m), ("lpm_pf", pf), ("lpm_shadow", m - (P[:, None, :] - _wv_in_out(T, S)[0][:, :, None]))]
    econ = _econ_from_margin(P, m, S, "lpm")
    return out + econ


FULL_CACHE_MIN = 3000      # only a run over all cases writes a variant cache (not the small what-if runs of tools/interpret.py)

# LP objective variants: group name -> arguments of solve_cases. Each gets its own cache and the same features as lpm.
LP_VARIANTS = {"lpv": dict(dump="value"), "lpl": dict(dump="value", loss=True), "lpt": dict(dump="value", loss="tunnel"),
               "lpt4": dict(dump="value", loss="tunnel", sc_scale=4.0)}


def lp_variant(T, tag):
    """Effective margin and power fraction (n, U, H) of an LP objective variant, cached like lp_margin."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    path = f"cache/{tag}_v1.npz"
    if os.path.exists(path):
        z = np.load(path)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["m"], z["pf"]
    m, pf, st = solve_cases(TOPO, T, np.arange(len(key)), lp=True, **LP_VARIANTS[tag])
    if len(key) < FULL_CACHE_MIN:
        return m, pf
    os.makedirs("cache", exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, m=m, pf=pf, status=st)
    os.replace(tmp, path)
    return m, pf


def _g_lp_variant(tag):
    def g(T, S):
        """The lpm features (margin, power fraction, shadow part, econ block) over an LP objective variant."""
        m, pf = lp_variant(T, tag)
        P = T["P"]
        return ([(f"{tag}_m", m), (f"{tag}_pf", pf), (f"{tag}_shadow", m - (P[:, None, :] - _wv_in_out(T, S)[0][:, :, None]))]
                + _econ_from_margin(P, m, S, tag))
    return g


# MILP objective variants, same idea: group name -> arguments of solve_cases
MILP_VARIANTS = {"milpv": dict(dump="value"), "milpl": dict(dump="value", loss=True),
                 "milpq": dict(dump="value", loss="tunnel", pq=True),
                 # the same without a time limit: the result does not depend on the speed of the machine
                 "milpqn": dict(dump="value", loss="tunnel", pq=True, time_limit=None),
                 # milpqn stopped at a 1 % gap: half the solve time (the slow cases spend it in the root node, so a node
                 # limit does not help), 0.8 % of the unit-hours differ on the slow cases (experiments/E0293_milp_timing)
                 "milpqg1": dict(dump="value", loss="tunnel", pq=True, time_limit=None, gap=1e-2),
                 "milpln": dict(dump="value", loss=True, time_limit=None)}


def milp_variant(T, tag):
    """u, pfrac (n, U, H) of a MILP objective variant, cached like milp_schedule."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    path = f"cache/{tag}_v1.npz"
    if os.path.exists(path):
        z = np.load(path)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["u"], z["pf"]
    u, pf, st = solve_cases(TOPO, T, np.arange(len(key)), **MILP_VARIANTS[tag])
    if len(key) < FULL_CACHE_MIN:
        return u, pf
    os.makedirs("cache", exist_ok=True)
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, u=u, pf=pf, status=st)
    os.replace(tmp, path)
    return u, pf


def _g_milp_variant(tag):
    def g(T, S):
        """The milp features (unit on / off, power fraction, share of the plant's units on, weekly on fraction, centred
        5 h mean of on / off) over a MILP objective variant."""
        u, pf = milp_variant(T, tag)
        u = np.nan_to_num(u, nan=0.0)
        pf = np.nan_to_num(pf, nan=0.0)
        plant = S["plant"].to_numpy()
        pfrac = np.empty_like(u)
        for p in np.unique(plant):
            m = plant == p
            pfrac[:, m] = u[:, m].mean(1, keepdims=True)
        return [(f"{tag}_u", u), (f"{tag}_pf", pf), (f"{tag}_plant_frac", pfrac), (f"{tag}_u_wk", u.mean(-1, keepdims=True)),
                (f"{tag}_u_roll5", _roll_sum(u, 5) / 5)]
    return g


def g_lpmwk(T, S):
    """Weekly view of the LP: the LP's weekly ON share per unit and for the whole system, the share of hours with a
    positive (and a near-zero, |m| < 5 EUR/MWh) LP margin, the weekly mean / std of the margin, and the hour's margin
    rank within the week minus (1 - LP weekly ON share): positive when the hour is among the LP's ON hours."""
    m, pf = lp_margin(T)
    wk = lambda x: np.broadcast_to(x[..., None], m.shape)  # noqa: E731
    pf_wk = pf.mean(2)
    rank = m.argsort(2).argsort(2) / (m.shape[2] - 1)
    return [("lpm_pf_wk", wk(pf_wk)), ("lpm_pf_sys_wk", wk(np.broadcast_to(pf_wk.mean(1, keepdims=True), pf_wk.shape))),
            ("lpm_on_wk", wk((m > 0).mean(2))), ("lpm_near_wk", wk((np.abs(m) < 5).mean(2))),
            ("lpm_m_wk", wk(m.mean(2))), ("lpm_m_wkstd", wk(m.std(2))), ("lpm_rank_gap", rank - (1 - pf_wk[..., None]))]


def commit_dp(M, pmin, pmax, sc, stc):
    """Single-unit commitment by dynamic programming over the hours of M (k, H) (EUR/MWh margin): on earns
    pmax x m when m > 0 and pmin x m otherwise, a start costs sc and a stop stc, the first and last state are free.
    Returns the max-marginal (best profit with the unit on at h - best with it off at h), (k, H)."""
    k, nh = M.shape
    g = pmax[:, None] * np.maximum(M, 0) + pmin[:, None] * np.minimum(M, 0)
    Fon, Foff = np.empty((k, nh)), np.empty((k, nh))
    Fon[:, 0], Foff[:, 0] = g[:, 0], 0.0
    for t in range(1, nh):
        Fon[:, t] = g[:, t] + np.maximum(Fon[:, t - 1], Foff[:, t - 1] - sc)
        Foff[:, t] = np.maximum(Foff[:, t - 1], Fon[:, t - 1] - stc)
    Bon, Boff = np.zeros((k, nh)), np.zeros((k, nh))
    for t in range(nh - 2, -1, -1):
        on_next = g[:, t + 1] + Bon[:, t + 1]
        Bon[:, t] = np.maximum(on_next, Boff[:, t + 1] - stc)
        Boff[:, t] = np.maximum(Boff[:, t + 1], on_next - sc)
    return (Fon + Bon) - (Foff + Boff)


def plant_commit_dp(G, sc, stc):
    """Plant commitment by dynamic programming: G (k, n_units, H) is the hourly profit of each unit when on, in the
    plant's start order; the state is the number of running units (the first ones in that order), and moving between
    states pays the start / stop costs (n_units,) of the units that change. First and last state are free. Returns,
    per unit, best profit with the unit on at h - best with it off (k, n_units, H)."""
    k, nu, nh = G.shape
    cum = np.concatenate([np.zeros((k, 1, nh)), np.cumsum(G, 1)], 1)              # profit of state s = first s units
    csc, cstc = np.concatenate([[0.0], np.cumsum(sc)]), np.concatenate([[0.0], np.cumsum(stc)])
    trans = np.array([[-(csc[b] - csc[a]) if b >= a else -(cstc[a] - cstc[b]) for b in range(nu + 1)]
                      for a in range(nu + 1)])                                      # trans[a, b]: from a to b units
    F = np.empty((k, nu + 1, nh))
    F[:, :, 0] = cum[:, :, 0]
    for t in range(1, nh):
        F[:, :, t] = cum[:, :, t] + (F[:, :, t - 1][:, :, None] + trans[None]).max(1)
    B = np.zeros((k, nu + 1, nh))
    for t in range(nh - 2, -1, -1):
        B[:, :, t] = (trans[None] + (cum[:, :, t + 1] + B[:, :, t + 1])[:, None, :]).max(2)
    V = F + B
    return np.stack([V[:, j + 1:].max(1) - V[:, :j + 1].max(1) for j in range(nu)], 1)


def g_pdp(T, S):
    """Plant commitment DP on the LP effective margin: units start in SHOP's order (Tokke G1 G3 G4 G2, Vinje G1 G2
    G3) with their own margins (head-loss scaled for the k-th unit) and start / stop costs; max-marginal of on vs
    off over the start cost and its sign. Single-unit plants reduce to the ucdp feature."""
    gen = TOPO["model"]["generator"]
    n = len(T["P"])
    m, _ = lp_margin(T)
    P = T["P"][:, None, :]
    m = P - head_loss_ratio(S)[None, :, None] * (P - m)
    d = np.zeros_like(m, dtype=np.float64)
    for p in S["plant"].unique():
        us = sorted(S.index[S["plant"] == p], key=lambda u: S.loc[u, "unit_order"])
        idx = [UNITS.index(u) for u in us]
        pmin, pmax = S.loc[us, "p_min"].to_numpy(float), S.loc[us, "p_max"].to_numpy(float)
        M = m[:, idx].astype(np.float64)
        G = pmax[None, :, None] * np.maximum(M, 0) + pmin[None, :, None] * np.minimum(M, 0)
        sc = S.loc[us, "start_cost"].to_numpy(float)
        stc = np.array([gen[u]["stopcost_const"] for u in us], float)
        d[:, idx] = plant_commit_dp(G, sc, stc)
    rel = d / (S["start_cost"].to_numpy(float)[None, :, None] + 1.0)
    return [("pdp_d", np.clip(rel, -50, 50)), ("pdp_on", (d > 0).astype(np.float32))]


def g_ucdp(T, S):
    """Single-unit commitment with the unit's real start / stop costs on the LP effective margin and on the intake water
    value margin: max-marginal of on vs off per hour (over the start cost), its sign, and the same with 3x start
    costs. Bridges short negative dips that the run features (positive stretches only) split."""
    gen = TOPO["model"]["generator"]
    n, U = len(T["P"]), len(UNITS)
    pmin, pmax = np.tile(S["p_min"].to_numpy(float), n), np.tile(S["p_max"].to_numpy(float), n)
    sc = np.tile(S["start_cost"].to_numpy(float), n)
    stc = np.tile(np.array([gen[u]["stopcost_const"] for u in UNITS], float), n)
    m, _ = lp_margin(T)
    wv_m = T["P"][:, None, :] - _wv_in_out(T, S)[0][:, :, None]
    out = []
    for tag, M, f in (("ucdp", m, 1.0), ("ucdp3", m, 3.0), ("ucdp_wv", wv_m, 1.0)):
        d = commit_dp(np.asarray(M, float).reshape(n * U, H), pmin, pmax, f * sc, f * stc).reshape(n, U, H)
        rel = d / (f * sc.reshape(n, U)[:, :, None] + 1.0)
        out += [(f"{tag}_d", np.clip(rel, -50, 50)), (f"{tag}_on", (d > 0).astype(np.float32))]
    return out


def g_lpmx(T, S):
    """Cross-unit view of the LP at the same hour: the LP power fraction of every unit (lpmx_pf_<k>, the same for every
    row of the case hour), the mean LP power fraction of the unit's plant siblings and the unit's margin rank within its
    plant (0 best, 1 worst)."""
    m, pf = lp_margin(T)
    plant = S["plant"].to_numpy()
    sib = np.zeros_like(pf)
    rank = np.zeros_like(m)
    for p in np.unique(plant):
        idx = np.flatnonzero(plant == p)
        if len(idx) < 2:
            continue
        tot = pf[:, idx].sum(1, keepdims=True)
        sib[:, idx] = (tot - pf[:, idx]) / (len(idx) - 1)
        rank[:, idx] = m[:, idx].argsort(1)[:, ::-1].argsort(1) / (len(idx) - 1)
    return [(f"lpmx_pf_{k}", _h(pf[:, k])) for k in range(len(UNITS))] + [("lpmx_sib_pf", sib), ("lpmx_rank", rank)]


LPMW_CACHE = "cache/lpmw_v1.npz"


def lp_margin_wv(T):
    """LP effective margins (2, n, U, H) with every end water value scaled by 0.9 and by 1.1, cached like lp_margin."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    if os.path.exists(LPMW_CACHE):
        z = np.load(LPMW_CACHE)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["m"]
    m = np.stack([solve_cases(TOPO, T, np.arange(len(key)), lp=True, wv_scale=s)[0] for s in (0.9, 1.1)])
    os.makedirs(os.path.dirname(LPMW_CACHE), exist_ok=True)
    tmp = LPMW_CACHE + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, m=m)
    os.replace(tmp, LPMW_CACHE)
    return m


def g_lpmw(T, S):
    """Water value sensitivity of the LP: effective margins with all end water values at 0.9x and 1.1x, the part of
    their spread the plain rescaling does not explain (network re-routing), and how many of the three LP solutions
    (0.9x, 1x, 1.1x) give a positive margin."""
    m0, _ = lp_margin(T)
    lo, hi = lp_margin_wv(T)
    P = T["P"][:, None, :]
    # with no re-routing, m(s) = P - s * (P - m0); the residual is the network's own response
    resid = (hi - lo) + 0.2 * (P - m0)
    npos = (lo > 0).astype(np.float32) + (m0 > 0) + (hi > 0)
    return [("lpmw_lo", lo), ("lpmw_hi", hi), ("lpmw_resid", resid), ("lpmw_npos", npos)]


LPSYS_CACHE = "cache/lpsys_v1.npz"


def lp_shadows(T):
    """Shadow values (n, 6, H) of water in six key reservoirs (EUR per MWh of the plant below), from the LP."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    if os.path.exists(LPSYS_CACHE):
        z = np.load(LPSYS_CACHE)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["sh"]
    m, pf, st, sh = solve_cases(TOPO, T, np.arange(len(key)), lp=True, shadows=True)
    os.makedirs(os.path.dirname(LPSYS_CACHE), exist_ok=True)
    tmp = LPSYS_CACHE + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, sh=sh)
    os.replace(tmp, LPSYS_CACHE)
    return sh


def g_lpsys(T, S):
    """System view of the LP: hourly shadow values of water in Vinjevatn, Vaamarvatn, Bandak, Byrtevatn, Vatjern and
    Foersvatn (EUR per MWh), the same for every unit, and their weekly means."""
    from src.shop_milp import SHADOW_RES
    sh = lp_shadows(T)
    out = []
    for k, (r, _) in enumerate(SHADOW_RES):
        out += [(f"lpsys_{r}", _h(sh[:, k])), (f"lpsys_{r}_wk", _c(sh[:, k].mean(1)))]
    return out


LPMF_CACHE = "cache/lpmf_v1.npz"


def lp_margin_fixed(T):
    """As lp_margin, with the unit states fixed to the MILP schedule (milp_schedule) before the LP."""
    import os
    from src.shop_milp import solve_cases
    key = pd.DatetimeIndex(T["start"]).asi8
    if os.path.exists(LPMF_CACHE):
        z = np.load(LPMF_CACHE)
        if len(z["key"]) == len(key) and (z["key"] == key).all():
            return z["m"]
    u, _ = milp_schedule(T)
    m, pf, st = solve_cases(TOPO, T, np.arange(len(key)), lp=True, fix_u=u)
    os.makedirs(os.path.dirname(LPMF_CACHE), exist_ok=True)
    tmp = LPMF_CACHE + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, key=key, m=m, status=st)
    os.replace(tmp, LPMF_CACHE)
    return m


def g_lpmf(T, S):
    """Effective margin from the LP with the unit states fixed to the MILP schedule (shadow values of water under that
    commitment): the margin, its z-score and the econ block over it."""
    m = lp_margin_fixed(T)
    return [("lpmf_m", m)] + _econ_from_margin(T["P"], m, S, "lpmf")


def head_loss_ratio(S):
    """Per unit: (marginal MW per m3/s of the plant's first unit) / (marginal MW per m3/s of this unit when it starts as
    the k-th unit in SHOP's start order), with all running units at their best-efficiency flow and the plant's main and
    penstock head losses (k Q^2) from the topology, at nominal head (intake highest level - outlet line). 1 for single
    unit plants; Tokke G3 / G4 / G2 1.011 / 1.043 / 1.079, Vinje G2 / G3 1.014 / 1.044."""
    m = TOPO["model"]
    gen, plant = m["generator"], m["plant"]
    out = np.ones(len(UNITS), np.float32)
    for p in S["plant"].unique():
        us = S.index[S["plant"] == p].tolist()
        if len(us) < 2:
            continue
        us = sorted(us, key=lambda u: S.loc[u, "unit_order"])
        pl = plant[p]
        head = TOPO["model"]["reservoir"][INTAKE[p]]["hrl"] - pl["outlet_line"]
        qs, pen, prev, first = {}, {}, 0.0, None
        for k, u in enumerate(us):
            cur = min(gen[u]["turb_eff_curves"], key=lambda c: abs(c["ref"] - head))
            qs[u] = (cur["x"][int(np.argmax(cur["y"]))], max(cur["y"]) / 100)
            pen.setdefault(gen[u]["penstock"], []).append(qs[u][0])
            Q = sum(q for q, _ in qs.values())
            tot = 0.0
            for v in us[:k + 1]:
                pq = sum(pen[gen[v]["penstock"]])
                h = head - float(pl["main_loss"][0]) * Q ** 2 - float(pl["penstock_loss"][gen[v]["penstock"] - 1]) * pq ** 2
                tot += 9.81e-3 * h * qs[v][0] * qs[v][1]
            marg = (tot - prev) / qs[u][0]
            prev = tot
            first = first or marg
            out[UNITS.index(u)] = first / marg
    return out


def g_hl(T, S):
    """Head-loss scaled thresholds: each unit's threshold multiplied by head_loss_ratio (the k-th unit of a plant needs a
    higher price per MWh because the plant's head losses grow with its total flow). Margins over the scaled LP threshold
    (price - ratio x (price - lpm_m)) and the scaled Totak-Vinjevatn system threshold, plus the econ block over the
    first."""
    r = head_loss_ratio(S)[None, :, None]
    m, _ = lp_margin(T)
    P = T["P"]
    m_hl = P[:, None, :] - r * (P[:, None, :] - m)
    sys_thr = 0.35 * _wv_end(T, "Totak") + 0.65 * _wv_end(T, "Vinjevatn")
    out = [("hl_ratio", np.broadcast_to(r, m.shape)), ("hl_sys_m", P[:, None, :] - r * sys_thr[:, None, None])]
    return out + _econ_from_margin(P, m_hl, S, "hl")


def _signed_dist(A):
    """A: bool (R, H). Hours to the nearest change of state, positive while on and negative while off; H if it never changes."""
    R = A.shape[0]
    change = A[:, 1:] != A[:, :-1]
    back, fwd = np.full((R, H), H, np.int32), np.full((R, H), H, np.int32)
    for t in range(1, H):
        back[:, t] = np.where(change[:, t - 1], 1, np.minimum(back[:, t - 1] + 1, H))
    for t in range(H - 2, -1, -1):
        fwd[:, t] = np.where(change[:, t], 1, np.minimum(fwd[:, t + 1] + 1, H))
    d = np.minimum(back, fwd)
    return np.where(A, d, -d).astype(np.float32)


def g_plan(T, S):
    """Structure of the LP and MILP plans over the week: signed hours to the nearest switch of the MILP schedule, of the
    LP on / off state (power fraction above 0.02) and of the centred 13 h mean of the LP margin; run lengths and number of
    MILP starts; the rank of the LP margin in the week; and the LP power of the plant handed to the units in start order."""
    u, _ = milp_variant(T, "milpqn")
    m, pf = lp_variant(T, "lpt")
    u = np.nan_to_num(u, nan=0.0)
    n, U = m.shape[:2]
    on, lp_on = u > 0.5, pf > 0.02
    flat = lambda x: x.reshape(n * U, H)  # noqa: E731
    back = lambda x: x.reshape(n, U, H)  # noqa: E731
    run_u = _runs(flat(on), flat(u))[0]
    run_lp = _runs(flat(lp_on), flat(pf))[0]
    pmax = S["p_max"].to_numpy(np.float32)[None, :, None]
    unit = np.zeros_like(pf)
    plant, order = S["plant"].to_numpy(), S["unit_order"].to_numpy()
    for p in np.unique(plant):
        idx = np.flatnonzero(plant == p)
        share = (pf[:, idx] * pmax[:, idx]).sum(1, keepdims=True) / pmax[:, idx].sum()
        unit[:, idx] = np.clip(share * len(idx) - order[idx][None, :, None], 0, 1)
    return [("plan_u_dist", back(_signed_dist(flat(on)))), ("plan_u_runlen", back(run_u)),
            ("plan_u_starts", _u((u[:, :, 1:] > u[:, :, :-1]).sum(-1).astype(np.float32))),
            ("plan_lp_on", lp_on.astype(np.float32)), ("plan_lp_dist", back(_signed_dist(flat(lp_on)))),
            ("plan_lp_runlen", back(run_lp)), ("plan_m13_dist", back(_signed_dist(flat(_roll_sum(m, 13) > 0)))),
            ("plan_m_rank", _rank_last(m)), ("plan_lp_unit", unit)]


def g_xplant(T, S, milp_tag="milpqn"):
    """What the LP and the MILP do in every plant, the same for all rows of a case hour: LP share of the plant power and
    MILP share of its units on at the hour, the same two as weekly means, and the LP margin of the first unit of the plant."""
    u, _ = milp_variant(T, milp_tag)
    m, pf = lp_variant(T, "lpt")
    u = np.nan_to_num(u, nan=0.0)
    pmax = S["p_max"].to_numpy(np.float32)
    plant, order = S["plant"].to_numpy(), S["unit_order"].to_numpy()
    out = []
    for p in S["plant"].unique():
        idx = np.flatnonzero(plant == p)
        lp = (pf[:, idx] * pmax[idx][None, :, None]).sum(1) / pmax[idx].sum()
        mi = u[:, idx].mean(1)
        name = p.replace(" ", "_")
        out += [(f"xp_lp_{name}", _h(lp)), (f"xp_milp_{name}", _h(mi)), (f"xp_lpw_{name}", _c(lp.mean(1))),
                (f"xp_milpw_{name}", _c(mi.mean(1))), (f"xp_m_{name}", _h(m[:, idx[np.argmin(order[idx])]]))]
    return out


def g_extra(T, S):
    """Price statistics of the week, the price before the case, head and run-of-river share of the unit."""
    P = T["P"]
    n = len(P)
    hours = np.arange(1, H + 1)
    price = pd.read_csv("data/kernel/Historical_day_ahead_price_2015_2025.csv")
    price["date"] = pd.to_datetime(price["date"], utc=True)
    price = price.set_index("date").iloc[:, 0].resample("h").mean()
    start = pd.DatetimeIndex(T["start"])
    past = price.rolling(14 * 24, min_periods=24).mean().reindex(start - pd.Timedelta(hours=1)).to_numpy(np.float32)
    q = np.quantile(P, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
    day = P.reshape(n, 7, 24)
    m = TOPO["model"]
    V0 = T["VOL"][:, 0]
    head = np.stack([np.interp(V0[:, RES.index(INTAKE[plant_of(u)])], m["reservoir"][INTAKE[plant_of(u)]]["vol_head"]["x"],
                               m["reservoir"][INTAKE[plant_of(u)]]["vol_head"]["y"]) - float(m["plant"][plant_of(u)]["outlet_line"])
                     for u in UNITS], 1).astype(np.float32)
    in_idx = S["in_idx"].to_numpy()
    inf = T["INF"][:, :, [INFLOW_COLS.index(RES[i]) for i in in_idx]].mean(1)
    out = [("p_cummean", _h(np.cumsum(P, 1) / hours[None, :])),
           ("p_restmean", _h(np.cumsum(P[:, ::-1], 1)[:, ::-1] / hours[::-1][None, :])),
           ("p_min", _c(P.min(1))), ("p_max", _c(P.max(1))), ("p_cv", _c(P.std(1) / (np.abs(P.mean(1)) + 1))),
           ("p_dayamp", _c((day.max(-1) - day.min(-1)).mean(1))), ("p_past14", _c(past)), ("p_vs_past", _c(P.mean(1) - past)),
           ("head", _u(head)), ("p_x_head", _h(P) * _u(head) / 100),
           ("ror", _u(inf / S["plant_q_max"].to_numpy(np.float32)[None, :])), ("inf_tot", _c(T["INF"].sum(2).mean(1)))]
    return out + [(f"p_q{int(a * 100)}", _c(q[k])) for k, a in enumerate((0.1, 0.25, 0.5, 0.75, 0.9))]


def g_rel_wk(T, S):
    """uses_future_volume = true. Net release over the week (Mm3) of every reservoir with storage records: start storage -
    storage at d+7 + the inflow of the week."""
    W = T["INF"].sum(1) * 3600 / 1e6
    return [(f"rel_wk_{r}", _c(T["VOL"][:, 0, RES.index(r)] - T["VOL"][:, 7, RES.index(r)] + W[:, INFLOW_COLS.index(r)]))
            for r in VOL_RES]


def _rank_desc(x):
    """Rank of each hour inside the week, 0 = the highest value."""
    return H - 1 - x.argsort(-1).argsort(-1)


# plant -> reservoirs that a tunnel joins into one intake
_POOL = {"Vinje": ["Vaamarvatn", "Totak", "Venemo"], "Songa": ["Songavatn", "Bitdalsvatn"], "Kjela": ["Foersvatn", "Bordalsvatn"]}


def g_wbal(T, S):
    """Water balance in hours of full discharge of the plant: local inflow, inflow from the plants above, free space and
    stock of the intake, the hours the plant must run not to spill and can run at all, the hours the price asks for
    clipped to these, and the room in the outlet including what the plant below takes away."""
    P = T["P"]
    n = len(P)
    plants = list(S["plant"].unique())
    V0, W, wve = T["VOL"][:, 0], T["INF"].sum(1) * 3600 / 1e6, T["WV"][:, 7]
    vmin = np.zeros_like(V0)
    for j, c in enumerate(MINV_COLS):
        vmin[:, RES.index(c)] = T["MINV"][:, 0, j]
    vmax = np.array([MAX_VOL[r] for r in RES], np.float32)
    pool = {p: [RES.index(r) for r in _POOL.get(p, [INTAKE[p]])] for p in plants}
    q = {p: float(S.loc[S["plant"] == p, "q_max"].sum()) * 3600 / 1e6 for p in plants}     # Mm3 per hour at full discharge
    inf = {p: W[:, [INFLOW_COLS.index(RES[i]) for i in pool[p]]].sum(1) / q[p] for p in plants}
    head = {p: (vmax[pool[p]] - V0[:, pool[p]]).sum(1) / q[p] for p in plants}
    stock = {p: np.maximum(V0[:, pool[p]] - vmin[:, pool[p]], 0).sum(1) / q[p] for p in plants}
    above = {p: (P > wve[:, [RES.index(INTAKE[p])]]).sum(1).astype(np.float32) for p in plants}

    def forced(tot, p):
        return np.clip(tot[p] - head[p], 0, H)

    def avail(tot, p):
        return np.clip(stock[p] + tot[p], 0, H)

    def prop(tot):
        return {p: np.clip(above[p], forced(tot, p), avail(tot, p)) for p in plants}

    first = prop(inf)
    up = {p: np.zeros(n, np.float32) + sum(first[u] * q[u] / q[p] for u in plants if OUTLET[u] and RES.index(OUTLET[u]) in pool[p])
          for p in plants}
    tot = {p: inf[p] + up[p] for p in plants}
    pr = prop(tot)
    room = {}
    for p in plants:
        r = OUTLET[p]
        if r is None or r not in VOL_RES:
            room[p] = np.full(n, np.nan, np.float32)            # the sea, or a reservoir without storage records
            continue
        i = RES.index(r)
        below = [d for d in plants if i in pool[d]]
        taken = pr[below[0]] * q[below[0]] if below else 0.0
        room[p] = np.clip((vmax[i] - V0[:, i] - W[:, INFLOW_COLS.index(r)] + taken) / q[p], -500, 1000)
    ui = [plants.index(plant_of(u)) for u in UNITS]

    def per_unit(d):
        return np.stack([d[p] for p in plants], 1)[:, ui]

    prop_u, room_u = per_unit(pr), per_unit(room)
    rank = _h(_rank_desc(P))
    cap = np.fmin(prop_u, room_u)
    return [("wb_inf_h", _u(per_unit(inf))), ("wb_up_h", _u(per_unit(up))), ("wb_head_h", _u(per_unit(head))),
            ("wb_stock_h", _u(per_unit(stock))), ("wb_forced_h", _u(per_unit({p: forced(tot, p) for p in plants}))),
            ("wb_avail_h", _u(per_unit({p: avail(tot, p) for p in plants}))), ("wb_prop_h", _u(prop_u)),
            ("wb_prop_rank", _u(prop_u) - rank), ("wb_dn_room", _u(room_u)), ("wb_cap_dn", _u(cap)),
            ("wb_cap_rank", _u(cap) - rank), ("wb_joint_k", _u(np.fmin(per_unit(above), room_u)))]


def g_pk(T, S):
    """Share of the week above the end water value of every plant, and the hours above the threshold minus the rank of the
    hour (positive = among the best hours), for the own intake and for the LP margin."""
    P = T["P"]
    wve = T["WV"][:, 7]
    out = [(f"pk_{p.replace(' ', '_')}", _c((P > wve[:, [RES.index(INTAKE[p])]]).mean(1))) for p in S["plant"].unique()]
    wv_in, _ = _wv_in_out(T, S)
    m, _ = lp_variant(T, "lpt")
    return out + [("topk", _u((P[:, None, :] > wv_in[:, :, None]).sum(-1)) - _h(_rank_desc(P))),
                  ("topk_lp", _u((m > 0).sum(-1)) - _rank_desc(m))]


def g_lpz(T, S):
    """From the LP: the hourly water value that the margin implies, its weekly mean and spread, the rank of the hour's
    margin inside the week, the weekly means, and the power fraction smoothed and one hour before and after."""
    m, pf = lp_variant(T, "lpt")
    wv = T["P"][:, None, :] - m
    return [("lpz_wv", wv), ("lpz_wv_wk", wv.mean(-1, keepdims=True)), ("lpz_wv_std", wv.std(-1, keepdims=True)),
            ("lpz_m_rank", _rank_last(m)), ("lpz_m_wk", m.mean(-1, keepdims=True)), ("lpz_pf_wk", pf.mean(-1, keepdims=True)),
            ("lpz_pf_prev", np.concatenate([pf[..., :1], pf[..., :-1]], -1)),
            ("lpz_pf_next", np.concatenate([pf[..., 1:], pf[..., -1:]], -1))] + [(f"lpz_pf_r{w}", _roll_sum(pf, w) / w) for w in (3, 5, 13, 25)]


def g_xp4(T, S):
    """The LP part of g_xplant for the LP with start and stop costs at 4x, which runs in blocks."""
    m, pf = lp_variant(T, "lpt4")
    pmax = S["p_max"].to_numpy(np.float32)
    plant, order = S["plant"].to_numpy(), S["unit_order"].to_numpy()
    out = []
    for p in S["plant"].unique():
        idx = np.flatnonzero(plant == p)
        lp = (pf[:, idx] * pmax[idx][None, :, None]).sum(1) / pmax[idx].sum()
        name = p.replace(" ", "_")
        out += [(f"xp4_lp_{name}", _h(lp)), (f"xp4_lpw_{name}", _c(lp.mean(1))), (f"xp4_m_{name}", _h(m[:, idx[np.argmin(order[idx])]]))]
    return out


def g_localt(T, S):
    """Hour and weekday in Norway and whether it is summer time; hod and dow in g_base are in UTC."""
    start = pd.DatetimeIndex(T["start"])
    n = len(start)
    t = (start.repeat(H) + pd.to_timedelta(np.tile(np.arange(H), n), unit="h")).tz_convert("Europe/Oslo")
    hod = t.hour.to_numpy().reshape(n, H)
    summer = (hod - np.arange(H)[None, :] % 24) % 24 == 2
    return [("hod_oslo", _h(hod)), ("dow_oslo", _h(t.dayofweek.to_numpy().reshape(n, H))), ("summer_time", _h(summer))]


def g_constr2(T, S):
    """Minimum flow in the gate of the unit's own intake, absolute and against the plant's discharge, the distance to the
    minimum volume in hours of full discharge, and the r_Vest_Vassdraget deficit as a share of the week and over 24 h."""
    n = len(T["P"])
    own = np.zeros((n, len(UNITS), H), np.float32)
    for j, u in enumerate(UNITS):
        c = "b_" + INTAKE[plant_of(u)]
        if c in MINF_COLS:
            own[:, j] = T["MINF"][:, :, MINF_COLS.index(c)]
    qmax = S["plant_q_max"].to_numpy(np.float32)
    rv = T["MINF"][:, :, MINF_COLS.index("r_Vest_Vassdraget")] - T["INF"][:, :, INFLOW_COLS.index("r_Vest_Vassdraget")]
    in_idx = S["in_idx"].to_numpy()
    vmin = np.zeros_like(T["VOL"][:, 0])
    for j, c in enumerate(MINV_COLS):
        vmin[:, RES.index(c)] = T["MINV"][:, 0, j]
    gap = (T["VOL"][:, 0, in_idx] - vmin[:, in_idx]) / (qmax[None, :] * 3600 / 1e6)
    return [("own_bypass", own), ("own_bypass_rel", own / qmax[None, :, None]), ("mv_gap_h", _u(gap)),
            ("vest_def_frac", _c((rv > 0).mean(1))), ("vest_def_r24", _h(_roll_sum(rv, 25) / 25))]


def g_ustat(T, S):
    """Fixed data of the unit as numbers, next to the categorical unit_id."""
    n = len(T["P"])
    return [("us_" + c, _u(np.broadcast_to(S[c].to_numpy(np.float32)[None, :], (n, len(UNITS)))))
            for c in ("p_min", "p_max", "start_cost", "n_units_plant", "unit_order", "plant_q_max")]


GROUPS = {**{t: _g_lp_variant(t) for t in LP_VARIANTS}, **{t: _g_milp_variant(t) for t in MILP_VARIANTS}, "wbal": g_wbal, "pk": g_pk, "lpz": g_lpz, "xp4": g_xp4, "localt": g_localt, "constr2": g_constr2, "ustat": g_ustat, "plan": g_plan, "xplant": g_xplant, "extra": g_extra, "rel_wk": g_rel_wk, "lpmwk": g_lpmwk, "pdp": g_pdp, "ucdp": g_ucdp, "lpmw": g_lpmw, "lpmx": g_lpmx, "hl": g_hl, "lpmf": g_lpmf, "lpsys": g_lpsys, "lpm": g_lpm, "milp": g_milp, "base": g_base, "prehist": g_prehist, "econ": g_econ, "constraints": g_constraints, "volume_future": g_volume_future,
          "mix": g_mix, "mix_econ": g_mix_econ, "sys": g_sys, "sys_econ": g_sys_econ, "sys_econ_hv": g_sys_econ_hv, "sys_hogga": g_sys_hogga, "wkdist": g_wkdist, "budget": g_budget, "lp": g_lp, "lp_hk": g_lp_hk, "spill": g_spill,
          "price_shape": g_price_shape, "wv_all": g_wv_all, "vol_all": g_vol_all, "inflow_all": g_inflow_all, "inflow_hr": g_inflow_hr}
# xplant over another MILP variant: the same feature names, so use it instead of xplant, not beside it
GROUPS.update({f"xplant_{t}": (lambda t: lambda T, S: g_xplant(T, S, t))(t) for t in MILP_VARIANTS})


def build_matrix(T, S, groups, params=None):
    """Returns (X float32 array of shape (n*U*H, F), feature names)."""
    n = len(T["P"])
    cols, names = [], []
    for g in groups:
        for name, arr in GROUPS[g](T, S):
            a = np.broadcast_to(np.asarray(arr, dtype=np.float32), (n, len(UNITS), H))
            cols.append(a.reshape(-1))
            names.append(name)
    X = np.empty((n * len(UNITS) * H, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        X[:, j] = c
    return X, names
