"""Write Short_notebook_1.ipynb (LightGBM, E0147) and Short_notebook_2.ipynb (LightGBM + unit NN, E0212) at the repo
root.

    python tools/build_short_notebooks.py

Both notebooks contain only the code their models use, copied from src/ (data.py, shop_milp.py with lp=True,
features.py, models.py, nn.py) with the unused options removed. Run tools/verify_notebook.py on them to check that they still
reproduce the submitted predictions.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent

HEADER = """
# Short notebook {k}: {title}

Kaggle team name: [52] The Kirks

| Name | Student ID |
|---|---|
| Alper Yarenbasi | 132483 |
| Larry Cheng | 139284 |
| Magnus Weedon-fekjaer | 159534 |

This notebook reproduces our selected Kaggle submission {k}. It starts from the raw competition data and writes
`submission.csv`.

{models_md}

Most features are margins, the price minus the value of the water a unit uses. The strongest ones come from a linear
program (LP) of the whole river system, solved for every case (section 3). The report explains how the features,
models and hyperparameters were chosen.

Scores: validation (2019-2021) {cv}, held-out year 2022 {holdout}, public leaderboard {public}.

**How to run.** Install the packages in `requirements.txt`, put the competition data in a folder `data/` next to this
notebook (or set the environment variable `UC_DATA_DIR`) and run all cells. {run_md}
"""

SETUP = """
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb
{torch_import}from joblib import Parallel, delayed
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

DATA_DIR = Path(os.environ.get("UC_DATA_DIR", "data"))   # folder with kernel/, extended/, prediction_mapping.csv
OUT_FILE = Path("submission.csv")
N_THREADS = 4
T0 = time.time()
{torch_setup}"""

LGBM_PARAMS = """
FEATURE_GROUPS = ["base", "wv_all", "econ", "constraints", "mix", "mix_econ", "sys", "sys_econ", "sys_econ_hv",
                  "vol_all", "inflow_all", "price_shape", "lpm"]

LGBM_PARAMS = {"learning_rate": 0.05, "num_leaves": 127, "min_data_in_leaf": 2000, "feature_fraction": 0.8,
               "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 255, "num_threads": N_THREADS}

MODELS = [
    {"name": "LightGBM", "type": "lgbm", "num_boost_round": 900, "categorical": ["unit_id"], "params": LGBM_PARAMS},
    {"name": "two-stage LightGBM", "type": "level", "level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS},
]
SEEDS = [0, 1, 2]       # every model is trained once per seed and the predictions are averaged
"""

NN_PARAMS = LGBM_PARAMS.rstrip("\n") + """

# the unit network (section 5); its weight in the blend is NN_WEIGHT, the two LightGBM models share the rest
NN = {"width": 256, "gru": 256, "layers": 2, "dropout": 0.2, "lr": 5e-4, "weight_decay": 1e-4, "epochs": 60,
      "batch_size": 8}
NN_SEEDS = [0]
NN_WEIGHT = 0.1
"""

DATA = '''
UNITS = ["Hogga_G1", "Tokke_G1", "Tokke_G2", "Tokke_G3", "Tokke_G4", "Lio_G1", "Byrte_G1",
         "Vinje_G1", "Vinje_G2", "Vinje_G3", "Haukeli_G1", "Songa_G1", "Kjela_G1", "Vesle Kjela_G1"]
NU = len(UNITS)
H = 168                 # hours in one case
RES = ["Kjelavatn", "Staavatn", "Langesae", "Foersvatn", "Venemo", "Botnedalsvatn", "Bitdalsvatn",
       "Vaamarvatn", "Langeidvatn", "Totak", "Songavatn", "Vinjevatn", "Bandak", "Bordalsvatn",
       "Byrtevatn", "Hyljelihyl", "Vatjern"]
INFLOW_COLS = RES + ["r_Vest_Vassdraget"]
MINF_COLS = ["b_Kjelavatn", "b_Hyljelihyl", "b_Vinjevatn", "b_Byrtevatn", "b_Bandak", "r_Vest_Vassdraget"]
MINV_COLS = ["Totak", "Byrtevatn", "Staavatn"]

# intake and outlet reservoir of each plant, from the topology file.
# Lio discharges into the river r_Vest_Vassdraget, which flows into Bandak; Hogga discharges to the sea.
INTAKE = {"Hogga": "Bandak", "Tokke": "Vinjevatn", "Lio": "Byrtevatn", "Byrte": "Botnedalsvatn",
          "Vinje": "Vaamarvatn", "Haukeli": "Vatjern", "Songa": "Songavatn", "Kjela": "Foersvatn",
          "Vesle Kjela": "Kjelavatn"}
OUTLET = {"Hogga": None, "Tokke": "Bandak", "Lio": "Bandak", "Byrte": "Byrtevatn", "Vinje": "Vinjevatn",
          "Haukeli": "Vinjevatn", "Songa": "Totak", "Kjela": "Hyljelihyl", "Vesle Kjela": "Foersvatn"}


def plant_of(unit):
    return unit.rsplit("_", 1)[0]          # "Tokke_G3" -> "Tokke"


def load_raw(data_dir):
    d = Path(data_dir)

    def read(path):
        df = pd.read_csv(d / path)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.set_index("date")

    raw = {
        "price": read("kernel/Historical_day_ahead_price_2015_2025.csv").iloc[:, 0].resample("h").mean(),
        "inflow": read("kernel/Historical_inflow_1958_2025.csv").loc["2014-12-01":],
        "volume": read("kernel/Historical_volume_2015_2024.csv"),
        "wv": read("kernel/Synthetic_water_value_2015_2024.csv"),
        "min_flow": read("extended/Constraint_min_flow.csv"),
        "min_vol": read("extended/Constraint_min_volume.csv"),
        "topology": yaml.safe_load((d / "extended/Tokke_Vinje_topology.yaml").read_text()),
    }
    labels = pd.read_csv(d / "kernel/Unit_commitment_decisions.csv")
    labels["starttime"] = pd.to_datetime(labels["starttime"], utc=True)
    test = pd.read_csv(d / "prediction_mapping.csv")
    test["starttime"] = pd.to_datetime(test["starttime"], utc=True)
    label_cols = [c for c in labels.columns if c.startswith("result_committed_")]
    raw["train_cases"] = labels[["Run No", "starttime"]].reset_index(drop=True)
    raw["test_cases"] = test[["Run No", "starttime"]].reset_index(drop=True)
    raw["Y"] = labels[label_cols].to_numpy(np.int8).reshape(len(labels), NU, H)
    raw["sample_cols"] = list(pd.read_csv(d / "sample_submission.csv", nrows=1).columns)
    assert raw["sample_cols"][1:] == label_cols
    return raw


def _hourly(series_or_df, starts):
    idx = starts.repeat(H) + pd.to_timedelta(np.tile(np.arange(H), len(starts)), unit="h")
    return series_or_df.reindex(idx).to_numpy()


def _daily(df, starts, ndays=8):
    idx = starts.repeat(ndays) + pd.to_timedelta(np.tile(np.arange(ndays), len(starts)), unit="D")
    return df.reindex(idx).to_numpy()


def case_tensors(raw, starts):
    """The inputs of every case as arrays. A case starts at 00:00 UTC and covers 168 hours.
        P     (n, 168)       hourly price
        INF   (n, 168, 18)   hourly inflow per reservoir and river
        VOL   (n, 8, 17)     storage at the start of day 0..7 (only day 0 is used)
        WV    (n, 8, 17)     water value at the start of day 0..7 (day 0 = start, day 7 = end of the week)
        MINF  (n, 168, 6)    minimum flow constraints
        MINV  (n, 168, 3)    minimum volume constraints
    """
    starts = pd.DatetimeIndex(starts)
    n = len(starts)
    T = {
        "P": _hourly(raw["price"], starts).reshape(n, H),
        "INF": _hourly(raw["inflow"][INFLOW_COLS], starts).reshape(n, H, len(INFLOW_COLS)),
        "VOL": _daily(raw["volume"][RES], starts).reshape(n, 8, len(RES)),
        "WV": _daily(raw["wv"][RES], starts).reshape(n, 8, len(RES)),
        "MINF": _hourly(raw["min_flow"][MINF_COLS], starts).reshape(n, H, len(MINF_COLS)),
        "MINV": _hourly(raw["min_vol"][MINV_COLS], starts).reshape(n, H, len(MINV_COLS)),
    }
    for k, v in T.items():
        assert not np.isnan(v).any(), f"missing values in {k}"
        T[k] = v.astype(np.float32)
    T["start"] = pd.Series(starts)
    return T
'''

LP = '''
TUN_MAX = 300.0          # m3/s, bound on free tunnel flow
PEN_VOL = 1e6            # EUR per Mm3 of soft volume violation
PEN_FLOW = 1e4           # EUR per (m3/s x h) of minimum flow shortfall
M3S_H = 0.0036           # Mm3 per (m3/s x h)
# units of the same plant start in this order in the labels (Tokke G1 >= G3 >= G4 >= G2, Vinje G1 >= G2 >= G3)
START_ORDER = [("Tokke_G1", "Tokke_G3"), ("Tokke_G3", "Tokke_G4"), ("Tokke_G4", "Tokke_G2"),
               ("Vinje_G1", "Vinje_G2"), ("Vinje_G2", "Vinje_G3")]


class RiverSystem:
    """The network from the topology file: reservoirs, rivers, tunnels, plants and units."""

    def __init__(self, topo):
        m = topo["model"]
        self.res = m["reservoir"]
        self.riv = m["river"]
        self.gen = m["generator"]
        self.plant = m["plant"]
        self.tun = m["tunnel"]
        conns = topo["connections"]
        kind = {}
        for c in conns:
            kind[c["from"]] = c["from_type"]
            kind[c["to"]] = c["to_type"]
        self.kind = kind
        self.down = {}                                   # object -> objects directly below it (not generators)
        self.up = {}
        for c in conns:
            if c["from_type"] == "generator":
                continue
            self.down.setdefault(c["from"], []).append(c["to"])
            self.up.setdefault(c["to"], []).append(c["from"])
        self.rivers = [o for o, k in kind.items() if k == "river"]
        self.tunnels = list(self.tun)
        self.plants = list(self.plant)
        # rivers whose flow is the sum of upstream rivers / plants (no reservoir source)
        self.agg = [r for r in self.rivers if any(kind[u] in ("river", "plant") for u in self.up.get(r, []))]
        self.free_tun = [t for t in self.tunnels if all(kind[d] == "reservoir" for d in self.down.get(t, []))]
        self.plant_src = {p: self.up.get(p, []) for p in self.plants}                  # reservoirs or tunnels
        self.plant_dst = {p: (self.down.get(p, [None]) or [None])[0] for p in self.plants}

    def level(self, r, v):
        c = self.res[r]["vol_head"]
        return float(np.interp(v, c["x"], c["y"]))

    def conversions(self, V0):
        """MW per m3/s for every unit: 9.81e-3 x head x best turbine efficiency x best generator efficiency, with the
        head from the start levels of the intake and outlet (V0: reservoir -> storage in Mm3)."""
        cg = {}
        for p in self.plants:
            src = self.plant_src[p][0]
            r_in = src if self.kind[src] == "reservoir" else self.up[src][0]
            h_in = self.level(r_in, V0[r_in])
            dst = self.plant_dst[p]
            h_out = self.plant[p]["outlet_line"]
            if dst is not None and self.kind[dst] == "reservoir":
                h_out = max(h_out, self.level(dst, V0[dst]))
            head = max(h_in - h_out, 1.0)
            for g in UNITS:
                if plant_of(g) != p:
                    continue
                curves = self.gen[g]["turb_eff_curves"]
                cur = min(curves, key=lambda c: abs(c["ref"] - head))
                eta = max(cur["y"]) / 100 * max(self.gen[g]["gen_eff_curve"]["y"]) / 100
                cg[g] = 9.81e-3 * head * eta
        return cg


def _river_cost(rv):
    if "flow_cost_const" in rv:
        return float(rv["flow_cost_const"])
    if "flow_cost_curve" in rv:
        c = rv["flow_cost_curve"]
        return float(c["y"][1] / max(c["x"][1], 1e-6))
    return 0.0


def solve_case_lp(system, T, i):
    """Solves the LP of case i. Returns the effective margin (14, 168) in EUR/MWh and the power of each unit as a
    fraction of its maximum (14, 168)."""
    G, R = len(UNITS), len(RES)
    rivers, ftun = system.rivers, system.free_tun
    ptun = [t for t in system.tunnels if t not in ftun]
    nR, nT, nP = len(rivers), len(ftun), len(ptun)
    # variables of one hour: on u | power p | start su | stop sd | river flow | free tunnel | plant tunnel | storage V |
    #                        above max volume | below zero | min flow shortfall | min volume shortfall
    off = {}
    k = 0
    for name, n in (("u", G), ("p", G), ("su", G), ("sd", G), ("f", nR), ("t", nT), ("pt", nP), ("V", R),
                    ("over", R), ("under", R), ("mf", len(MINF_COLS)), ("mv", len(MINV_COLS))):
        off[name] = (k, n)
        k += n
    nv = k
    N = nv * H

    def ix(name, j, h):
        return h * nv + off[name][0] + j

    V0 = {r: float(T["VOL"][i, 0, RES.index(r)]) for r in RES}
    cg = system.conversions(V0)
    P = T["P"][i].astype(np.float64)
    wv_end = T["WV"][i, 7]
    INF = T["INF"][i]
    MINF, MINV = T["MINF"][i], T["MINV"][i]

    c = np.zeros(N)                 # cost of each variable (the LP minimises)
    lb = np.zeros(N)
    ub = np.full(N, np.inf)
    rows, cols, vals, lo, hi = [], [], [], [], []
    nrow = [0]

    def add(entries, l, u):
        """Adds the constraint l <= sum(coef x variable) <= u."""
        r = nrow[0]
        for j, v in entries:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        lo.append(l)
        hi.append(u)
        nrow[0] += 1

    gi = {g: j for j, g in enumerate(UNITS)}
    ri = {r: j for j, r in enumerate(RES)}
    bal = np.zeros((R, H), np.int64)                     # row index of each reservoir balance
    rvi = {r: j for j, r in enumerate(rivers)}
    for h in range(H):
        for j, g in enumerate(UNITS):
            gd = system.gen[g]
            q = [cc["x"] for cc in gd["turb_eff_curves"]]
            pmax = min(gd["p_max"], cg[g] * max(x[-1] for x in q))
            pmin = min(gd["p_min"], pmax)
            ub[ix("u", j, h)] = 1
            ub[ix("su", j, h)] = 1
            ub[ix("sd", j, h)] = 1
            # every MWh earns the price and costs the end water value of the plant's intake reservoir
            c[ix("p", j, h)] = -P[h] + float(wv_end[RES.index(INTAKE[plant_of(g)])])
            c[ix("su", j, h)] = gd["startcost_const"]
            c[ix("sd", j, h)] = gd.get("stopcost_const", 0)
            add([(ix("p", j, h), 1), (ix("u", j, h), -pmax)], -np.inf, 0)
            add([(ix("p", j, h), 1), (ix("u", j, h), -pmin)], 0, np.inf)
            if h > 0:
                add([(ix("su", j, h), 1), (ix("u", j, h), -1), (ix("u", j, h - 1), 1)], 0, np.inf)
                add([(ix("sd", j, h), 1), (ix("u", j, h - 1), -1), (ix("u", j, h), 1)], 0, np.inf)
        for a, b in START_ORDER:
            add([(ix("u", gi[a], h), 1), (ix("u", gi[b], h), -1)], 0, np.inf)
        for j, rname in enumerate(rivers):
            rv = system.riv.get(rname, {})
            c[ix("f", j, h)] = _river_cost(rv)
            ub[ix("f", j, h)] = float(rv.get("max_flow_const", 1e4))
        for j in range(nT):
            lb[ix("t", j, h)] = -TUN_MAX
            ub[ix("t", j, h)] = TUN_MAX
        for j in range(nP):
            ub[ix("pt", j, h)] = TUN_MAX
        for j, r in enumerate(RES):
            c[ix("over", j, h)] = PEN_VOL
            c[ix("under", j, h)] = PEN_VOL
            mx = float(system.res[r]["max_vol"])
            add([(ix("V", j, h), 1), (ix("over", j, h), -1)], -np.inf, mx)
            add([(ix("V", j, h), 1), (ix("under", j, h), 1)], 0, np.inf)
        for j, col in enumerate(MINF_COLS):
            c[ix("mf", j, h)] = PEN_FLOW
            add([(ix("f", rvi[col], h), 1), (ix("mf", j, h), 1)], float(MINF[h, j]), np.inf)
        for j, col in enumerate(MINV_COLS):
            c[ix("mv", j, h)] = PEN_VOL
            add([(ix("V", ri[col], h), 1), (ix("mv", j, h), 1)], float(MINV[h, j]), np.inf)

    def plant_q(p, h):
        """Discharge of plant p in m3/s as (variable, coefficient) terms."""
        return [(ix("p", gi[g], h), 1.0 / cg[g]) for g in UNITS if plant_of(g) == p]

    def inflow_terms(obj, h):
        """Water arriving at obj from rivers, plants and tunnels above it, m3/s, as (variable, coefficient) terms."""
        out = []
        for u in system.up.get(obj, []):
            k_ = system.kind[u]
            if k_ == "river":
                out.append((ix("f", rvi[u], h), 1.0))
            elif k_ == "plant":
                out += plant_q(u, h)
            elif k_ == "tunnel" and u in ftun:
                out.append((ix("t", ftun.index(u), h), 1.0))
        return out

    for h in range(H):
        # rivers fed by other rivers or plants: flow = sum of inputs + own inflow
        for rname in system.agg:
            terms = [(ix("f", rvi[rname], h), 1.0)] + [(j, -v) for j, v in inflow_terms(rname, h)]
            own = float(INF[h, INFLOW_COLS.index(rname)]) if rname in INFLOW_COLS else 0.0
            add(terms, own, own)
        # plants fed by tunnels: discharge = sum of the tunnel flows
        for p in system.plants:
            tsrc = [s for s in system.plant_src[p] if s in ptun]
            if tsrc:
                add(plant_q(p, h) + [(ix("pt", ptun.index(s), h), -1.0) for s in tsrc], 0, 0)
        # reservoir balances: V_h - V_{h-1} - 0.0036 (in - out) = 0.0036 inflow
        for r in RES:
            j = ri[r]
            terms = [(ix("V", j, h), 1.0)]
            if h > 0:
                terms.append((ix("V", j, h - 1), -1.0))
            ins = inflow_terms(r, h)
            outs = []
            for d in system.down.get(r, []):
                k_ = system.kind[d]
                if k_ == "river":
                    outs.append((ix("f", rvi[d], h), 1.0))
                elif k_ == "plant":
                    outs += plant_q(d, h)
                elif k_ == "tunnel":
                    outs.append((ix("t", ftun.index(d), h), 1.0) if d in ftun else (ix("pt", ptun.index(d), h), 1.0))
            terms += [(jj, -M3S_H * v) for jj, v in ins] + [(jj, M3S_H * v) for jj, v in outs]
            rhs = M3S_H * float(INF[h, INFLOW_COLS.index(r)]) + (V0[r] if h == 0 else 0.0)
            bal[j, h] = nrow[0]
            add(terms, rhs, rhs)

    # solve with HiGHS; equality rows are kept apart so that their duals (shadow prices) can be read back
    A = coo_matrix((vals, (rows, cols)), shape=(nrow[0], N)).tocsr()
    lo, hi = np.array(lo), np.array(hi)
    eq = lo == hi
    up = ~eq & np.isfinite(hi)
    dn = ~eq & np.isfinite(lo)
    A_ub = vstack([A[up], -A[dn]]).tocsr()
    b_ub = np.concatenate([hi[up], -lo[dn]])
    eq_idx = np.cumsum(eq) - 1                           # row -> position among the equality rows
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A[eq], b_eq=lo[eq], bounds=np.c_[lb, ub], method="highs")

    marg = np.full((G, H), np.nan, np.float32)
    pf = np.full((G, H), np.nan, np.float32)
    if res.status == 0:
        v = -res.eqlin.marginals[eq_idx[bal]]            # (R, H) value of one more Mm3 of water, EUR
        x = res.x.reshape(H, nv)
        pm = np.array([system.gen[g]["p_max"] for g in UNITS])[:, None]
        pf = (x[:, off["p"][0]:off["p"][0] + G].T / pm).astype(np.float32)
        for j, g in enumerate(UNITS):
            p = plant_of(g)
            src = system.plant_src[p][0]
            r_in = src if system.kind[src] == "reservoir" else system.up[src][0]
            dst = system.plant_dst[p]
            while dst is not None and system.kind[dst] == "river":          # Lio -> r_Vest_Vassdraget -> Bandak
                d = system.down.get(dst, [])
                dst = d[0] if d else None
            v_out = v[RES.index(dst)] if dst is not None else 0.0
            w = (v[RES.index(r_in)] - v_out) * M3S_H / cg[g]                # EUR per MWh
            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) - w).astype(np.float32)
    return marg, pf


def lp_all_cases(topo, T):
    """Solves the LP of every case in parallel. Returns margin and power fraction, both (n, 14, 168)."""

    def run(chunk):
        system = RiverSystem(topo)
        return [solve_case_lp(system, T, i) for i in chunk]

    n = len(T["P"])
    chunks = np.array_split(np.arange(n), max(1, min(n, 64)))
    parts = Parallel(n_jobs=-1)(delayed(run)(ch) for ch in chunks if len(ch))
    flat = [r for part in parts for r in part]
    return np.stack([r[0] for r in flat]), np.stack([r[1] for r in flat])
'''

FEATURES = '''
MAX_VOL = {}            # reservoir -> max volume (Mm3), filled by unit_static


def unit_static(topology):
    """Fixed data per unit from the topology."""
    gen = topology["model"]["generator"]
    res = topology["model"]["reservoir"]
    MAX_VOL.update({r: float(res[r]["max_vol"]) for r in RES})
    S = pd.DataFrame(index=UNITS)
    S["unit_id"] = np.arange(NU)
    S["in_idx"] = [RES.index(INTAKE[plant_of(u)]) for u in UNITS]
    S["out_idx"] = [RES.index(OUTLET[plant_of(u)]) if OUTLET[plant_of(u)] else -1 for u in UNITS]
    S["p_max"] = [gen[u]["p_max"] for u in UNITS]
    S["start_cost"] = [gen[u]["startcost_const"] for u in UNITS]
    S["in_max_vol"] = [res[INTAKE[plant_of(u)]]["max_vol"] for u in UNITS]
    return S


# shape helpers: every feature is broadcast to (cases, units, hours)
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
    """Unit, time, price and the water value of the unit's intake reservoir."""
    n = len(T["P"])
    P = T["P"]
    in_idx = S["in_idx"].to_numpy()
    wv_s, wv_e = T["WV"][:, 0, :], T["WV"][:, 7, :]
    wve_in = wv_e[:, in_idx]
    wvs_in = wv_s[:, in_idx]
    vol_in = T["VOL"][:, 0, in_idx] / S["in_max_vol"].to_numpy()[None, :]
    inf_in = T["INF"][:, :, [INFLOW_COLS.index(RES[i]) for i in in_idx]]  # (n, 168, U)
    start = pd.DatetimeIndex(T["start"])
    hours = np.arange(H)
    pmean, pstd = P.mean(1), P.std(1) + 1e-3
    return [
        ("unit_id", np.broadcast_to(S["unit_id"].to_numpy()[None, :, None], (n, NU, H))),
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


# the 17 water value series are only 9 different ones; one reservoir of each
WV_GROUPS = ["Kjelavatn", "Foersvatn", "Totak", "Botnedalsvatn", "Songavatn", "Vatjern", "Vinjevatn", "Bandak",
             "Byrtevatn"]
# reservoirs with real storage data (Hyljelihyl and Vatjern are constant)
VOL_RES = [r for r in RES if r not in ("Hyljelihyl", "Vatjern")]


def g_wv_all(T, S):
    """Price minus the end water value of all 9 water value groups, the end value and its change over the week."""
    P = T["P"]
    out = []
    for r in WV_GROUPS:
        i = RES.index(r)
        we, ws = T["WV"][:, 7, i], T["WV"][:, 0, i]
        out += [(f"pmwv_{r}", _h(P - we[:, None])), (f"wve_{r}", _c(we)), (f"wvtrend_{r}", _c(ws - we))]
    return out


def g_vol_all(T, S):
    """Start storage of every reservoir as a fraction of its max volume."""
    return [(f"vol0_{r}", _c(T["VOL"][:, 0, RES.index(r)] / MAX_VOL[r])) for r in VOL_RES]


def g_inflow_all(T, S):
    """Mean inflow over the week for every reservoir and the river."""
    return [(f"infwk_{c}", _c(T["INF"][:, :, j].mean(1))) for j, c in enumerate(INFLOW_COLS)]


def _runs(A, M):
    """A: bool (R, H) state, M: float (R, H) margin. For every hour: the length of the run of equal state it belongs
    to, the sum of M over that run, and the position inside the run (0..1)."""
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
    """Centred rolling sum over w hours along the last axis (cut at the edges of the week)."""
    c = np.concatenate([np.zeros(M.shape[:-1] + (1,), M.dtype), np.cumsum(M, -1)], -1)
    lo = np.clip(np.arange(H) - w // 2, 0, H)
    hi = np.clip(np.arange(H) + (w - w // 2), 0, H)
    return c[..., hi] - c[..., lo]


def _econ_for(P, wv, S, tag):
    """Econ features of the margin price - wv, for thresholds wv (n, U)."""
    return _econ_from_margin(P, P[:, None, :] - wv[:, :, None], S, tag)


def _econ_from_margin(P, M, S, tag):
    """Run, rolling and daily features of an hourly margin M (n, U, H). A run is a block of hours with the margin
    on the same side of 0; run_value compares the margin earned in the run with the start cost of the unit."""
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
    """Econ features against the end water value of the unit's intake and of its outlet."""
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    wve = T["WV"][:, 7, :]
    wv_in = wve[:, in_idx]
    wv_out = np.where(out_idx[None, :] >= 0, wve[:, np.maximum(out_idx, 0)], 0.0).astype(np.float32)
    return _econ_for(T["P"], wv_in, S, "in") + _econ_for(T["P"], wv_out, S, "out") + [
        ("wve_out", _u(wv_out)), ("p_minus_wve_out", _h(T["P"]) - _u(wv_out)), ("wv_in_minus_out", _u(wv_in - wv_out))]


def g_constraints(T, S):
    """Hourly min flow and min volume constraints, the min flow deficit of r_Vest_Vassdraget against its own inflow,
    and the start storage above the min volume (fraction of max volume)."""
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


def g_price_shape(T, S):
    """Shape of the price curve in the week: ranks, z-scores and differences."""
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
    # rank of the hour among the remaining hours of the week
    rem = np.array([(P[:, t:] < P[:, t:t + 1]).mean(1) for t in range(H)]).T
    out.append(("p_rank_remaining", _h(rem.astype(np.float32))))
    return out


def _wv_in_out(T, S):
    """End water values of each unit's intake and outlet (outlet = intake for Hogga, which discharges to the sea)."""
    in_idx, out_idx = S["in_idx"].to_numpy(), S["out_idx"].to_numpy()
    wve = T["WV"][:, 7, :]
    wv_in = wve[:, in_idx]
    wv_out = np.where(out_idx[None, :] >= 0, wve[:, np.maximum(out_idx, 0)], wv_in).astype(np.float32)
    return wv_in, wv_out


def g_mix(T, S):
    """Margins over thresholds between the intake and outlet water value, (1 - a) wv_in + a wv_out."""
    wv_in, wv_out = _wv_in_out(T, S)
    return [(f"mix{int(a * 100)}_m", T["P"][:, None, :] - ((1 - a) * wv_in + a * wv_out)[:, :, None])
            for a in (0.2, 0.4, 0.6, 0.8)]


def g_mix_econ(T, S):
    """Econ features over the threshold 0.4 wv_in + 0.6 wv_out."""
    wv_in, wv_out = _wv_in_out(T, S)
    return _econ_for(T["P"], 0.4 * wv_in + 0.6 * wv_out, S, "mix60")


def _wv_end(T, r):
    return T["WV"][:, 7, RES.index(r)]


def g_sys(T, S):
    """Margins over mixed thresholds of the Tokke-Vinje system, the same for every unit. Vinjevatn is small, so Tokke
    and Vinje follow a mix of the Totak and Vinjevatn water values, and Haukeli a mix of Vatjern and Vinjevatn."""
    to, vi, va = _wv_end(T, "Totak"), _wv_end(T, "Vinjevatn"), _wv_end(T, "Vatjern")
    P = T["P"]
    out = [(f"sys_tv{int(a * 100)}_m", _h(P - ((1 - a) * to + a * vi)[:, None])) for a in (0.5, 0.65, 0.8)]
    out.append(("sys_hv50_m", _h(P - (0.5 * va + 0.5 * vi)[:, None])))
    return out


def g_sys_econ(T, S):
    """Econ features over 0.35 Totak + 0.65 Vinjevatn, for every unit."""
    thr = 0.35 * _wv_end(T, "Totak") + 0.65 * _wv_end(T, "Vinjevatn")
    return _econ_for(T["P"], np.repeat(thr[:, None], NU, 1), S, "sys")


def g_sys_econ_hv(T, S):
    """Econ features over 0.5 Vatjern + 0.5 Vinjevatn (Haukeli's threshold), for every unit."""
    thr = 0.5 * _wv_end(T, "Vatjern") + 0.5 * _wv_end(T, "Vinjevatn")
    return _econ_for(T["P"], np.repeat(thr[:, None], NU, 1), S, "syshv")


def g_lpm(T, S):
    """The LP effective margin, the LP power fraction, the part of the margin that comes from the shadow prices, and
    econ features over the LP margin. Needs T["LPM"] and T["LPPF"] from lp_all_cases."""
    m, pf = T["LPM"], T["LPPF"]
    P = T["P"]
    out = [("lpm_m", m), ("lpm_pf", pf), ("lpm_shadow", m - (P[:, None, :] - _wv_in_out(T, S)[0][:, :, None]))]
    return out + _econ_from_margin(P, m, S, "lpm")


GROUPS = {"base": g_base, "wv_all": g_wv_all, "econ": g_econ, "constraints": g_constraints, "mix": g_mix,
          "mix_econ": g_mix_econ, "sys": g_sys, "sys_econ": g_sys_econ, "sys_econ_hv": g_sys_econ_hv,
          "vol_all": g_vol_all, "inflow_all": g_inflow_all, "price_shape": g_price_shape, "lpm": g_lpm}


def build_matrix(T, S, groups):
    """One row per (case, unit, hour), ordered case, unit, hour (the column order of the submission).
    Returns X (float32, rows x features) and the feature names."""
    n = len(T["P"])
    features = [(name, arr) for g in groups for name, arr in GROUPS[g](T, S)]
    X = np.empty((n * NU * H, len(features)), dtype=np.float32)
    for j, (name, arr) in enumerate(features):
        X[:, j] = np.broadcast_to(np.asarray(arr, dtype=np.float32), (n, NU, H)).reshape(-1)
    return X, [name for name, arr in features]
'''

LGBM_CLASS = '''
class LGBM:
    def __init__(self, cfg, names):
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.cat = [c for c in cfg.get("categorical", ["unit_id"]) if c in names]
        self.names = names

    def dataset(self, X, y):
        ds = lgb.Dataset(X, label=y, weight=None, feature_name=self.names, categorical_feature=self.cat,
                         params={"max_bin": self.params.get("max_bin", 255), "verbose": -1,
                                 "num_threads": self.params.get("num_threads", 0)},
                         free_raw_data=True)
        ds.construct()
        return ds

    def fit(self, ds, seed):
        p = dict(self.params, objective="binary", bagging_seed=seed, feature_fraction_seed=seed,
                 extra_seed=seed, verbose=-1)
        return lgb.train(p, ds, num_boost_round=self.rounds)

    def predict(self, m, X):
        return m.predict(X, num_threads=self.params.get("num_threads", 0))


MODEL_CLASSES = {"lgbm": LGBM}
'''

LEVEL_CLASS = '''
class LevelModel:
    """Two-stage model.
    Stage 1: for every (case, unit) a LightGBM regression predicts the share of hours ON in the week from the weekly
    means of the hourly features. The training cases are split into 5 blocks in time; each block gets its stage-1
    predictions from a model trained on the other 4 blocks, so stage 2 never sees predictions on data the model was
    trained on. New cases get the average of the 5 block models.
    Stage 2: the hourly model with the stage-1 logit of the unit (level_z) and of all 14 units (level_u0..13) added."""

    def __init__(self, cfg, names):
        self.n_blocks = 5
        self.level_params = {"learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.7,
                             "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0}
        self.level_rounds = 600
        self.n_threads = cfg["params"].get("num_threads", cfg["params"].get("nthread", 0))
        stage2 = MODEL_CLASSES[cfg["level_base"]]
        self.base = stage2(cfg, names + ["level_z"] + [f"level_u{u}" for u in range(NU)])
        self.level_models = None

    def _weekly_means(self, X):
        n = len(X) // (NU * H)
        return X.reshape(n, NU, H, -1).mean(2).reshape(n * NU, -1)

    def _fit_level(self, A, t):
        p = dict(self.level_params, objective="cross_entropy", verbose=-1, seed=0, num_threads=self.n_threads)
        return lgb.train(p, lgb.Dataset(A, label=t), num_boost_round=self.level_rounds)

    def _with_level(self, X, z):
        z_unit = np.repeat(z.astype(np.float32), H)[:, None]                         # logit of the row's unit
        z_all = np.repeat(z.reshape(-1, NU).astype(np.float32), NU * H, 0)           # logits of all 14 units
        return np.hstack([X, z_unit, z_all])

    def dataset(self, X, y):
        A = self._weekly_means(X)
        t = y.reshape(-1, H).mean(1)                                                 # weekly ON share
        n = len(A) // NU
        blocks = np.array_split(np.arange(n), self.n_blocks)
        z = np.zeros(len(A))
        self.level_models = []
        for b in blocks:
            rows = (b[:, None] * NU + np.arange(NU)).ravel()
            train = np.setdiff1d(np.arange(len(A)), rows)
            m = self._fit_level(A[train], t[train])
            z[rows] = m.predict(A[rows], raw_score=True, num_threads=self.n_threads)
            self.level_models.append(m)
        return self.base.dataset(self._with_level(X, z), y)

    def fit(self, ds, seed):
        return self.base.fit(ds, seed)

    def predict(self, m, X):
        A = self._weekly_means(X)
        z = np.mean([lm.predict(A, raw_score=True, num_threads=self.n_threads) for lm in self.level_models], 0)
        return self.base.predict(m, self._with_level(X, z))


def make_model(cfg, names):
    if cfg["type"] == "level":
        return LevelModel(cfg, names)
    return MODEL_CLASSES[cfg["type"]](cfg, names)
'''

NN_CLASS = '''
def build_unit_net(n_in, width, gru, layers, dropout):
    """Network over the features of a case, (B, 14, 168, F). Each unit's 168-hour sequence goes through the same
    encoder: a linear layer plus a learned vector per unit, 4 residual convolutions that look 1, 2, 4 and 8 hours apart,
    and a bidirectional GRU. The mean over the 14 units (the system context) is mixed back in before the output layer,
    so every unit sees what the others are doing. Output: logits (B, 14, 168)."""

    class Block(nn.Module):
        def __init__(self, d, dil):
            super().__init__()
            self.conv = nn.Conv1d(d, d, 5, padding=2 * dil, dilation=dil)
            self.norm = nn.LayerNorm(d)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)

        def forward(self, x):                      # x (B, L, d)
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)
            return x + self.drop(self.act(self.norm(h)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Dropout(dropout))
            self.emb = nn.Embedding(NU, width)
            self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 8)])
            self.gru = nn.GRU(width, gru, num_layers=layers, batch_first=True, bidirectional=True,
                              dropout=dropout if layers > 1 else 0.0)
            d = 2 * gru + width
            self.sys = nn.Sequential(nn.Linear(d, d), nn.GELU())
            self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

        def forward(self, x):                      # (B, U, L, F)
            B, U, L, _ = x.shape
            h = self.inp(x) + self.emb.weight[None, :, None, :]
            h = self.blocks(h.reshape(B * U, L, -1))
            g, _ = self.gru(h)
            z = torch.cat([g, h], -1).reshape(B, U, L, -1)
            s = self.sys(z.mean(1, keepdim=True)).expand(-1, U, -1, -1)
            return self.head(torch.cat([z, s], -1)).squeeze(-1)

    return Net()


def standardize_in_place(X, n_train_rows, chunk=1_000_000):
    """Scales every feature with the mean / std of the training rows (every 7th row) and clips to +-8, since some
    margins and run values have long tails. Works in place on X to save memory: the trees are done with it."""
    mu = np.nanmean(X[:n_train_rows][::7], 0)
    sd = np.nanstd(X[:n_train_rows][::7], 0) + 1e-4
    for k in range(0, len(X), chunk):
        X[k:k + chunk] = np.clip(np.nan_to_num((X[k:k + chunk] - mu) / sd), -8, 8)


def fit_predict_unit_nn(Xtr, Ytr, Xpr, cfg, seed):
    """Xtr (n, 14, 168, F) standardised, Ytr (n, 14, 168); returns probabilities for Xpr, shape (m, 14, 168).
    The data stays in CPU memory; each batch of 8 cases is moved to the GPU. On GPUs that support it the forward pass
    runs in bfloat16 (autocast), which is about twice as fast."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    xt, yt, xp = torch.from_numpy(Xtr), torch.tensor(Ytr, dtype=torch.float32), torch.from_numpy(Xpr)
    net = build_unit_net(Xtr.shape[-1], cfg["width"], cfg["gru"], cfg["layers"], cfg["dropout"]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    steps = epochs * int(np.ceil(len(xt) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        tot = 0.0
        for k in range(0, len(xt), bs):
            b = perm[k:k + bs]
            xb, yb = xt[b].to(DEVICE, non_blocking=True), yt[b].to(DEVICE, non_blocking=True)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
                loss = lossf(net(xb).float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"    epoch {ep + 1}/{epochs} train loss {tot / len(xt):.4f}, {time.time() - T0:.0f} s")
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=BF16):
        for k in range(0, len(xp), 32):
            out.append(torch.sigmoid(net(xp[k:k + 32].to(DEVICE)).float()).cpu().numpy())
    return np.concatenate(out)
'''

RUN = """
raw = load_raw(DATA_DIR)
n_train, n_test = len(raw["train_cases"]), len(raw["test_cases"])
starts = pd.concat([raw["train_cases"]["starttime"], raw["test_cases"]["starttime"]], ignore_index=True)
T = case_tensors(raw, starts)            # training cases first, then test cases
print(f"{n_train} training and {n_test} test cases")
"""

RUN_LP = """
T["LPM"], T["LPPF"] = lp_all_cases(raw["topology"], T)
print(f"LP solved for {len(T['LPM'])} cases, {time.time() - T0:.0f} s")
"""

RUN_FEATURES = """
S = unit_static(raw["topology"])
X, names = build_matrix(T, S, FEATURE_GROUPS)
n_train_rows = n_train * NU * H
X_train, X_test = X[:n_train_rows], X[n_train_rows:]
y_train = raw["Y"].reshape(-1).astype(np.float32)
print(f"feature matrix {X.shape}, {time.time() - T0:.0f} s")
"""

TRAIN = """
def train_and_predict(cfg):
    \"\"\"Trains one model on all training cases once per seed; returns the mean test probability (cases, 14, 168).\"\"\"
    model = make_model(cfg, names)
    ds = model.dataset(X_train, y_train)
    preds = []
    for seed in SEEDS:
        m = model.fit(ds, seed)
        preds.append(model.predict(m, X_test))
        print(f"  {cfg['name']}, seed {seed} done, {time.time() - T0:.0f} s")
    return np.mean(preds, 0).reshape(n_test, NU, H)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


L = 0.0
for cfg in MODELS:
    L = L + 0.5 * logit(train_and_predict(cfg))      # equal weights in logit space
"""

PROB = """
prob = (1 / (1 + np.exp(-L))).reshape(n_test, -1)
"""

TRAIN_NN = """
standardize_in_place(X, n_train_rows)                # the trees are done with X
X_cases = X.reshape(n_train + n_test, NU, H, -1)     # views, no copies
p_nn = 0.0
for seed in NN_SEEDS:
    p_nn = p_nn + fit_predict_unit_nn(X_cases[:n_train], raw["Y"], X_cases[n_train:], NN, seed) / len(NN_SEEDS)
    print(f"  unit NN, seed {seed} done, {time.time() - T0:.0f} s")
prob = (1 / (1 + np.exp(-((1 - NN_WEIGHT) * L + NN_WEIGHT * logit(p_nn))))).reshape(n_test, -1)
"""

WRITE = """
sub = pd.DataFrame(prob, columns=raw["sample_cols"][1:])
sub.insert(0, "Run No", raw["test_cases"]["Run No"].to_numpy())
assert list(sub.columns) == raw["sample_cols"] and len(sub) == 725
sub.to_csv(OUT_FILE, index=False, float_format="%.6f")
print("wrote", OUT_FILE, sub.shape, f"total {time.time() - T0:.0f} s")
"""

TORCH_SETUP = """torch.set_num_threads(N_THREADS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
print("network device:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "| bfloat16:", BF16)
"""

MODELS_TREES = """The prediction is the average (in logit space) of two models trained on the same 193 features:

1. LightGBM on one row per (case, unit, hour).
2. A two-stage model. Stage 1 (LightGBM) predicts the share of hours each unit is ON in the week. Stage 2 (LightGBM) is
   the hourly model with the 14 weekly predictions of the case added as features."""

MODELS_NN = """The prediction blends three models trained on the same 193 features:

1. LightGBM on one row per (case, unit, hour).
2. A two-stage model. Stage 1 (LightGBM) predicts the share of hours each unit is ON in the week. Stage 2 (LightGBM) is
   the hourly model with the 14 weekly predictions of the case added as features.
3. A neural network that reads the features of a case as one 168-hour sequence per unit, so it sees the order of the
   hours and the 14 units of the case together.

In logit space: 0.9 x (average of the two LightGBM models) + 0.1 x network. The network alone is weaker than the trees,
but its errors differ from theirs."""

RUN_CPU = """CPU only. On 4 cores and 32 GB RAM it takes about 100 minutes and uses at
most 16 GB of memory."""

RUN_NN = """The LightGBM part runs on the CPU (4 cores, 32 GB RAM, about 100 minutes).
The neural network needs one GPU: install a CUDA build of PyTorch 2.14.1 (pytorch.org lists the pip command for each
CUDA version). We ran it on IDUN on one NVIDIA A100 (PyTorch 2.14.1, CUDA 13.0, 4 CPU cores, 32 GB RAM): 115 minutes in
total and at most 16 GB of memory, the network about 10 minutes of it. Without a GPU the notebook still runs, but the network then takes about 17 hours."""

def physics(text, old, new):
    assert text.count(old) == 1, old[:70]
    return text.replace(old, new)


# Candidate notebooks: the same system as a MILP and an LP, with dumped water priced and head losses per started unit
LP_MILP = LP
LP_MILP = physics(LP_MILP, """               ("Vinje_G1", "Vinje_G2"), ("Vinje_G2", "Vinje_G3")]
""", """               ("Vinje_G1", "Vinje_G2"), ("Vinje_G2", "Vinje_G3")]
START_SEQ = {"Tokke": ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"], "Vinje": ["Vinje_G1", "Vinje_G2", "Vinje_G3"]}
""")
LP_MILP = physics(LP_MILP, '''        """MW per m3/s for every unit: 9.81e-3 x head x best turbine efficiency x best generator efficiency, with the
        head from the start levels of the intake and outlet (V0: reservoir -> storage in Mm3)."""
        cg = {}
''', '''        """MW per m3/s for every unit and MWh per Mm3 for every plant, from the start levels of the intake and outlet
        (V0: reservoir -> storage in Mm3) and the best efficiencies. Units start in START_SEQ at their best discharge
        and each gets the power it adds to the plant after the head losses of tunnel and penstocks, so a later unit
        gets less out of the same water."""
        cg, ep = {}, {}
''')
LP_MILP = physics(LP_MILP, """            head = max(h_in - h_out, 1.0)
            for g in UNITS:
                if plant_of(g) != p:
                    continue
                curves = self.gen[g]["turb_eff_curves"]
                cur = min(curves, key=lambda c: abs(c["ref"] - head))
                eta = max(cur["y"]) / 100 * max(self.gen[g]["gen_eff_curve"]["y"]) / 100
                cg[g] = 9.81e-3 * head * eta
        return cg
""", """            head = max(h_in - h_out, 1.0)
            main = float(self.plant[p].get("main_loss", [0])[0])       # YAML reads 6e-06 as text
            pens = [float(x) for x in self.plant[p].get("penstock_loss", [0])]
            started, Qp, before, best = [], {}, 0.0, 0.0
            for g in START_SEQ.get(p, [g for g in UNITS if plant_of(g) == p]):
                curves = self.gen[g]["turb_eff_curves"]
                cur = min(curves, key=lambda c: abs(c["ref"] - head))
                eta = max(cur["y"]) / 100 * max(self.gen[g]["gen_eff_curve"]["y"]) / 100
                q = float(cur["x"][int(np.argmax(cur["y"]))])
                pen = self.gen[g].get("penstock", 1) - 1
                Qp[pen] = Qp.get(pen, 0.0) + q
                started.append((pen, q, eta))
                Q = sum(Qp.values())
                now = sum(9.81e-3 * (head - main * Q ** 2 - pens[pj] * Qp[pj] ** 2) * ej * qj for pj, qj, ej in started)
                cg[g] = (now - before) / q
                before = now
                best = max(best, cg[g])
            ep[p] = best / M3S_H
        return cg, ep

    def water_potential(self, ep, wv_end):
        \"\"\"EUR per Mm3 charged to water on its main route from an object to the sea when every plant passed costs its
        own intake water value per MWh. Returns the value per reservoir and a function for any other object.\"\"\"
        memo = {}

        def fed_plant(r):
            for p in self.plants:
                for s_ in self.plant_src[p]:
                    if s_ == r or (self.kind[s_] == "tunnel" and self.up[s_][0] == r):
                        return p
            return None

        def follow(obj, depth=0):
            if obj is None or depth > 30:
                return 0.0
            k = self.kind[obj]
            if k == "reservoir":
                return pot(obj, depth + 1)
            if k in ("river", "tunnel"):
                d = self.down.get(obj, [])
                return follow(d[0], depth + 1) if d else 0.0
            if k == "plant":
                return charge(obj) + follow(self.plant_dst[obj], depth + 1)
            return 0.0

        def charge(p):
            return ep[p] * float(wv_end[RES.index(INTAKE[p])])

        def pot(r, depth=0):
            if r in memo:
                return memo[r]
            memo[r] = 0.0
            p = fed_plant(r)
            if p is not None:
                val = charge(p) + follow(self.plant_dst[p], depth)
            else:
                outs = self.down.get(r, [])
                pick = ([o for o in outs if self.kind[o] == "tunnel"] + [o for o in outs if o.startswith("r_")]
                        + [o for o in outs if o.startswith("b_")] + outs)
                val = follow(pick[0], depth) if pick else 0.0
            memo[r] = val
            return val

        return {r: pot(r) for r in RES}, follow
""")
LP_MILP = physics(LP_MILP, '''def solve_case_lp(system, T, i):
    """Solves the LP of case i. Returns the effective margin (14, 168) in EUR/MWh and the power of each unit as a
    fraction of its maximum (14, 168)."""
''', '''def solve_case(system, T, i, lp):
    """Solves case i. With lp=True the LP relaxation: returns the effective margin (14, 168) in EUR/MWh and the power of
    each unit as a fraction of its maximum (14, 168). With lp=False the MILP: returns the unit states and the power
    fractions."""
''')
LP_MILP = physics(LP_MILP, """    cg = system.conversions(V0)
""", """    cg, ep = system.conversions(V0)
    wv_ratio = {g: ep[plant_of(g)] * M3S_H / cg[g] for g in UNITS}   # an MWh of a later unit costs more water
""")
LP_MILP = physics(LP_MILP, """    ub = np.full(N, np.inf)
    rows, cols""", """    ub = np.full(N, np.inf)
    integ = np.zeros(N)
    rows, cols""")
LP_MILP = physics(LP_MILP, """    rvi = {r: j for j, r in enumerate(rivers)}
    for h in range(H):
""", """    rvi = {r: j for j, r in enumerate(rivers)}
    # a river leaving a reservoir costs the water value it skips, so a plant cannot pass its water around the plant below
    pot, follow = system.water_potential(ep, wv_end)
    dump_cost = {}
    for rname in rivers:
        src = [u for u in system.up.get(rname, []) if system.kind[u] == "reservoir"]
        if src:
            dump_cost[rname] = max(0.0, pot[src[0]] - follow(rname)) * M3S_H
    for h in range(H):
""")
LP_MILP = physics(LP_MILP, """            ub[ix("u", j, h)] = 1
""", """            integ[ix("u", j, h)] = 1
            ub[ix("u", j, h)] = 1
""")
LP_MILP = physics(LP_MILP, """            c[ix("p", j, h)] = -P[h] + float(wv_end[RES.index(INTAKE[plant_of(g)])])
""", """            c[ix("p", j, h)] = -P[h] + float(wv_end[RES.index(INTAKE[plant_of(g)])]) * wv_ratio[g]
""")
LP_MILP = physics(LP_MILP, """            c[ix("f", j, h)] = _river_cost(rv)
""", """            c[ix("f", j, h)] = _river_cost(rv) + dump_cost.get(rname, 0.0)
""")
LP_MILP = physics(LP_MILP, """    # solve with HiGHS; equality rows are kept apart so that their duals (shadow prices) can be read back
    A = coo_matrix((vals, (rows, cols)), shape=(nrow[0], N)).tocsr()
    lo, hi = np.array(lo), np.array(hi)
""", """    A = coo_matrix((vals, (rows, cols)), shape=(nrow[0], N)).tocsr()
    lo, hi = np.array(lo), np.array(hi)
    pm = np.array([system.gen[g]["p_max"] for g in UNITS])[:, None]
    if not lp:
        res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
                   options={"time_limit": MILP_TIME_LIMIT, "mip_rel_gap": MILP_GAP, "disp": False})
        if res.x is None:
            return np.zeros((G, H), np.float32), np.zeros((G, H), np.float32)
        x = res.x.reshape(H, nv)
        return (x[:, off["u"][0]:off["u"][0] + G].T.round().astype(np.float32),
                (x[:, off["p"][0]:off["p"][0] + G].T / pm).astype(np.float32))

    # the LP with HiGHS; equality rows are kept apart so that their duals (shadow prices) can be read back
""")
LP_MILP = physics(LP_MILP, """        x = res.x.reshape(H, nv)
        pm = np.array([system.gen[g]["p_max"] for g in UNITS])[:, None]
        pf = (x""", """        x = res.x.reshape(H, nv)
        pf = (x""")
LP_MILP = physics(LP_MILP, """            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) - w).astype(np.float32)
""", """            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) * wv_ratio[g] - w).astype(np.float32)
""")
LP_MILP = physics(LP_MILP, '''def lp_all_cases(topo, T):
    """Solves the LP of every case in parallel. Returns margin and power fraction, both (n, 14, 168)."""
''', '''def solve_all_cases(topo, T, lp):
    """Solves every case in parallel. Returns two arrays (n, 14, 168), see solve_case."""
''')
LP_MILP = physics(LP_MILP, """        return [solve_case_lp(system, T, i) for i in chunk]
""", """        return [solve_case(system, T, i, lp) for i in chunk]
""")
LP_MILP = physics(LP_MILP, """M3S_H = 0.0036           # Mm3 per (m3/s x h)
""", """M3S_H = 0.0036           # Mm3 per (m3/s x h)
MILP_TIME_LIMIT = 60.0   # s per case
MILP_GAP = 1e-3
""")

RUN_LP_MILP = """
T["LPM"], T["LPPF"] = solve_all_cases(raw["topology"], T, lp=True)
print(f"LP solved for {len(T['LPM'])} cases, {time.time() - T0:.0f} s")
T["MILPU"], T["MILPPF"] = solve_all_cases(raw["topology"], T, lp=False)
print(f"MILP solved for {len(T['MILPU'])} cases, {time.time() - T0:.0f} s")
"""

FEATURES_MILP = FEATURES
FEATURES_MILP = physics(FEATURES_MILP, '''def g_lpm(T, S):
    """The LP effective margin, the LP power fraction, the part of the margin that comes from the shadow prices, and
    econ features over the LP margin. Needs T["LPM"] and T["LPPF"] from lp_all_cases."""
    m, pf = T["LPM"], T["LPPF"]
    P = T["P"]
    out = [("lpm_m", m), ("lpm_pf", pf), ("lpm_shadow", m - (P[:, None, :] - _wv_in_out(T, S)[0][:, :, None]))]
    return out + _econ_from_margin(P, m, S, "lpm")
''', '''def g_lpl(T, S):
    """The LP effective margin, the LP power fraction, the part of the margin that comes from the shadow prices, and
    econ features over the LP margin. Needs T["LPM"] and T["LPPF"] from solve_all_cases."""
    m, pf = T["LPM"], T["LPPF"]
    P = T["P"]
    out = [("lpl_m", m), ("lpl_pf", pf), ("lpl_shadow", m - (P[:, None, :] - _wv_in_out(T, S)[0][:, :, None]))]
    return out + _econ_from_margin(P, m, S, "lpl")


def g_milpl(T, S):
    """The MILP schedule: unit on / off, power fraction, share of the plant's units on, the unit's weekly on fraction and
    a centred 5 h mean of on / off."""
    u, pf = T["MILPU"], T["MILPPF"]
    plant = np.array([plant_of(g) for g in UNITS])
    pfrac = np.empty_like(u)
    for p in np.unique(plant):
        m = plant == p
        pfrac[:, m] = u[:, m].mean(1, keepdims=True)
    return [("milpl_u", u), ("milpl_pf", pf), ("milpl_plant_frac", pfrac), ("milpl_u_wk", u.mean(-1, keepdims=True)),
            ("milpl_u_roll5", _roll_sum(u, 5) / 5)]
''')
FEATURES_MILP = physics(FEATURES_MILP, '''"price_shape": g_price_shape, "lpm": g_lpm}''',
                        '''"price_shape": g_price_shape, "lpl": g_lpl,
          "milpl": g_milpl}''')

LGBM_PARAMS_MILP = physics(LGBM_PARAMS, '''"price_shape", "lpm"]''', '''"price_shape", "lpl", "milpl"]''')

MODELS_MILP = physics(MODELS_TREES, "the same 193 features", "the same 198 features")

RUN_MILP = """CPU only. On 4 cores and 32 GB RAM it takes about RUNTIME_MILP and uses at most 16 GB of memory. Most of that
time is the MILP (section 3). The MILP has a time limit per case, so another machine can get slightly different schedules
in the hardest cases and slightly different predictions (Spearman SPEARMAN_MILP between two of our runs)."""

SECTION3_LP = """
## 3. LP model of the river system

SHOP decides when the units run by optimising the whole river system. We wrote a simpler version of that problem as a
linear program (LP) for each case: all 17 reservoirs with their water balance, rivers, tunnels, the 14 units with
min / max power and start costs, and the minimum flow and volume constraints. Each MWh earns the price and costs the end
water value of the plant's intake reservoir.

From the solution we use the shadow price of water in each reservoir and hour (what one more cubic metre is worth
there). The effective margin of a unit is

    price - intake water value - (shadow price at the intake - shadow price at the outlet) per MWh

It is the threshold the unit really faces when the system is constrained, for example when Vinjevatn is full.
The LPs are solved with HiGHS (scipy), in parallel. This takes a few minutes.
"""

SECTION3_MILP = """
## 3. LP and MILP models of the river system

SHOP decides when the units run by optimising the whole river system. We wrote a simpler version of that problem for
each case: all 17 reservoirs with their water balance, rivers, tunnels, the 14 units with min / max power and start
costs, and the minimum flow and volume constraints. Each MWh earns the price and costs the end water value of the
plant's intake reservoir. Two details matter a lot:

- A river leaving a reservoir costs the water value it skips. Without this a plant can pass its water around the plant
  below at a small bypass cost, and the plants of a chain look independent of each other.
- Units start in a fixed order and each gets the power it adds to the plant after the head losses in tunnel and
  penstocks, so the later units of a plant need a higher price.

We solve the problem twice per case. The LP relaxation gives the shadow price of water in each reservoir and hour (what
one more cubic metre is worth there). The effective margin of a unit is

    price - intake water value x later unit factor - (shadow price at the intake - shadow price at the outlet) per MWh

The MILP has on / off decisions, so it knows the start costs, and gives a schedule for the week.
Both are solved with HiGHS (scipy), in parallel. The LPs take a few minutes, the MILPs a few hours.
"""

FEATURE_LP_MD = "- `lpm`: the LP effective margin from section 3, and econ features over it"
FEATURE_MILP_MD = """- `lpl`: the LP effective margin from section 3, and econ features over it
- `milpl`: the MILP schedule from section 3: on / off, power, share of the plant's units on, weekly on fraction"""

# E0226: the MILP also has convex PQ curves, and the tunnel into Vaamarvatn counts as head loss of Vinje
LP_MILPQ = LP_MILP
LP_MILPQ = physics(LP_MILPQ, """START_SEQ = {"Tokke": ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"], "Vinje": ["Vinje_G1", "Vinje_G2", "Vinje_G3"]}
""", """START_SEQ = {"Tokke": ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"], "Vinje": ["Vinje_G1", "Vinje_G2", "Vinje_G3"]}
FEED_TUNNEL = {"Vinje": "Totak_Vaamarvatn"}      # tunnel that carries the plant's discharge into its small intake
""")
LP_MILPQ = physics(LP_MILPQ, """            pens = [float(x) for x in self.plant[p].get("penstock_loss", [0])]
""", """            pens = [float(x) for x in self.plant[p].get("penstock_loss", [0])]
            if p in FEED_TUNNEL:
                main += float(self.tun[FEED_TUNNEL[p]]["loss_factor"])
""")
LP_MILPQ = physics(LP_MILPQ, """    def water_potential(self, ep, wv_end):
""", """    def pq_segments(self, g, c):
        \"\"\"Convex PQ curve of unit g at conversion c (MW per m3/s at the best point, so net head = c / (9.81e-3 x eta)):
        (pmin, qmin, pbest, qbest, pmax, qmax) from the turbine curve at that head and the generator curve.\"\"\"
        gd = self.gen[g]
        ge = gd["gen_eff_curve"]
        eta_g = max(ge["y"]) / 100
        cur0 = gd["turb_eff_curves"]
        net = c / (9.81e-3 * max(cur0[0]["y"]) / 100 * eta_g)
        cur = min(cur0, key=lambda cc: abs(cc["ref"] - net))
        net = c / (9.81e-3 * max(cur["y"]) / 100 * eta_g)
        x, y = np.asarray(cur["x"], float), np.asarray(cur["y"], float)

        def power(q):
            pt = 9.81e-3 * net * float(np.interp(q, x, y)) / 100 * q
            return pt * float(np.interp(pt, ge["x"], ge["y"])) / 100

        qb = float(x[int(np.argmax(y))])
        return power(float(x[0])), float(x[0]), power(qb), qb, power(float(x[-1])), float(x[-1])

    def water_potential(self, ep, wv_end):
""")
LP_MILPQ = physics(LP_MILPQ, """    each unit as a fraction of its maximum (14, 168). With lp=False the MILP: returns the unit states and the power
    fractions.\"\"\"
""", """    each unit as a fraction of its maximum (14, 168). With lp=False the MILP: returns the unit states and the power
    fractions. In the MILP the discharge of a unit follows its convex PQ curve: water at the minimum load, then two slopes
    to the best point and to full load, and the water value is charged on the discharge.\"\"\"
    pq = not lp
""")
LP_MILPQ = physics(LP_MILPQ, """                    ("over", R), ("under", R), ("mf", len(MINF_COLS)), ("mv", len(MINV_COLS))):
""", """                    ("over", R), ("under", R), ("mf", len(MINF_COLS)), ("mv", len(MINV_COLS)),
                    ("s1", G if pq else 0), ("s2", G if pq else 0)):
""")
LP_MILPQ = physics(LP_MILPQ, """    wv_ratio = {g: ep[plant_of(g)] * M3S_H / cg[g] for g in UNITS}   # an MWh of a later unit costs more water
""", """    wv_ratio = {g: ep[plant_of(g)] * M3S_H / cg[g] for g in UNITS}   # an MWh of a later unit costs more water
    pq_seg = {g: system.pq_segments(g, cg[g]) for g in UNITS} if pq else {}
""")
LP_MILPQ = physics(LP_MILPQ, """            add([(ix("p", j, h), 1), (ix("u", j, h), -pmin)], 0, np.inf)
""", """            add([(ix("p", j, h), 1), (ix("u", j, h), -pmin)], 0, np.inf)
            if pq:
                p0, q0, p1, q1, p2, q2 = pq_seg[g]
                charge = float(wv_end[RES.index(INTAKE[plant_of(g)])]) * ep[plant_of(g)] * M3S_H       # EUR per m3/s x h
                c[ix("p", j, h)] = -P[h]
                c[ix("u", j, h)] += charge * q0
                c[ix("s1", j, h)] = charge * (q1 - q0) / (p1 - p0)
                c[ix("s2", j, h)] = charge * (q2 - q1) / (p2 - p1)
                add([(ix("p", j, h), 1), (ix("u", j, h), -p0), (ix("s1", j, h), -1), (ix("s2", j, h), -1)], 0, 0)
                add([(ix("s1", j, h), 1), (ix("u", j, h), -(p1 - p0))], -np.inf, 0)
                add([(ix("s2", j, h), 1), (ix("u", j, h), -(p2 - p1))], -np.inf, 0)
""")
LP_MILPQ = physics(LP_MILPQ, """        return [(ix("p", gi[g], h), 1.0 / cg[g]) for g in UNITS if plant_of(g) == p]
""", """        if pq:
            out = []
            for g in UNITS:
                if plant_of(g) == p:
                    p0, q0, p1, q1, p2, q2 = pq_seg[g]
                    out += [(ix("u", gi[g], h), q0), (ix("s1", gi[g], h), (q1 - q0) / (p1 - p0)),
                            (ix("s2", gi[g], h), (q2 - q1) / (p2 - p1))]
            return out
        return [(ix("p", gi[g], h), 1.0 / cg[g]) for g in UNITS if plant_of(g) == p]
""")

FEATURES_MILPQ = FEATURES_MILP.replace("lpl", "lpt").replace("milpl", "milpq").replace("milpt", "milpq")
LGBM_PARAMS_MILPQ = physics(LGBM_PARAMS, '''"price_shape", "lpm"]''', '''"price_shape", "lpt", "milpq"]''')

SECTION3_MILPQ = physics(SECTION3_MILP, """The MILP has on / off decisions, so it knows the start costs, and gives a schedule for the week.
""", """The MILP has on / off decisions, so it knows the start costs, and gives a schedule for the week. In the MILP the water a
unit uses also follows its efficiency curve: water at the minimum load, then two slopes to the best point and to full load.
""")
FEATURE_MILPQ_MD = FEATURE_MILP_MD.replace("lpl", "lpt").replace("milpl", "milpq").replace("milpt", "milpq")

# The same system with a result that does not depend on the machine: no time limit on the MILP, and LightGBM in a fixed mode
LP_MILPQN = physics(LP_MILPQ, """options={"time_limit": MILP_TIME_LIMIT, "mip_rel_gap": MILP_GAP, "disp": False})""",
                    """options={"mip_rel_gap": MILP_GAP, "disp": False})""")
LP_MILPQN = physics(LP_MILPQN, "MILP_TIME_LIMIT = 60.0   # s per case\n", "")
LGBM_PARAMS_MILPQN = physics(LGBM_PARAMS_MILPQ, """"max_bin": 255, "num_threads": N_THREADS}""",
                             """"max_bin": 255, "num_threads": N_THREADS,
               "deterministic": True, "force_row_wise": True}""")
LEVEL_CLASS_DET = physics(LEVEL_CLASS, """verbose=-1, seed=0, num_threads=self.n_threads)""",
                          """verbose=-1, seed=0, num_threads=self.n_threads,
                 deterministic=True, force_row_wise=True)""")

RUN_MILPN = """CPU only. On 4 cores and 32 GB RAM it takes about RUNTIME_MILP and uses at most 16 GB of memory. Most of that
time is the MILP (section 3). The result does not depend on the speed of the machine: the MILP has no time limit, and the
models use fixed seeds and 4 threads.REPEATED"""

XGB_PARAMS = LGBM_PARAMS_MILPQ.split("LGBM_PARAMS =")[0] + """XGB_PARAMS = {"eta": 0.05, "grow_policy": "lossguide", "max_leaves": 127, "max_depth": 0, "min_child_weight": 50,
              "subsample": 0.7, "colsample_bytree": 0.8, "lambda": 1.0, "max_bin": 256, "nthread": N_THREADS}

MODELS = [{"name": "two-stage XGBoost", "type": "level", "level_base": "xgb", "num_boost_round": 800, "params": XGB_PARAMS}]
SEEDS = [0, 1, 2]       # the model is trained once per seed and the predictions are averaged
"""

XGB_CLASS = """
class XGB:
    def __init__(self, cfg, names):
        self.params = dict(cfg["params"])
        self.rounds = int(cfg["num_boost_round"])
        self.names = names

    def dataset(self, X, y):
        return xgb.QuantileDMatrix(X, label=y, feature_names=self.names, max_bin=self.params["max_bin"])

    def fit(self, ds, seed):
        p = dict(self.params, objective="binary:logistic", seed=seed, tree_method="hist")
        return xgb.train(p, ds, num_boost_round=self.rounds)

    def predict(self, m, X):
        return m.predict(xgb.DMatrix(X, feature_names=self.names))


MODEL_CLASSES = {"xgb": XGB}
"""

MODELS_XGB = """The final prediction comes from one two-stage XGBoost model: it first predicts how many hours each unit runs in the week
(LightGBM) and then adds these predictions as features to the hourly XGBoost model. It is trained on the same 198 features as
our other selected model, with 3 seeds that are averaged."""

SECTION5_XGB = """
## 5. Models

`XGB` is a small wrapper around the XGBoost library. `LevelModel` is the two-stage model: it first predicts how many hours
each unit runs in the week and then adds these predictions as features to the hourly model.
"""

SECTION6_XGB = """
## 6. Train and predict

The model is trained on all 2,922 training cases with 3 seeds and the predictions are averaged.
"""

TRAIN_ONE = physics(TRAIN, """    L = L + 0.5 * logit(train_and_predict(cfg))      # equal weights in logit space
""", """    L = L + logit(train_and_predict(cfg)) / len(MODELS)
""")

# E0246: the LP and MILP result of every plant on every row for both models, price statistics for the plain model only
FEATURES_ALLPLANTS = physics(FEATURES_MILPQ, '''    S["in_max_vol"] = [res[INTAKE[plant_of(u)]]["max_vol"] for u in UNITS]
''', '''    S["in_max_vol"] = [res[INTAKE[plant_of(u)]]["max_vol"] for u in UNITS]
    S["plant"] = [plant_of(u) for u in UNITS]
    # rank of the unit inside its plant (Tokke G1 G3 G4 G2 and Vinje G1 G2 G3 start in this order)
    order = {"Tokke_G1": 0, "Tokke_G3": 1, "Tokke_G4": 2, "Tokke_G2": 3, "Vinje_G1": 0, "Vinje_G2": 1, "Vinje_G3": 2}
    S["unit_order"] = [order.get(u, 0) for u in UNITS]
    # maximum discharge (m3/s): last point of the unit's turbine efficiency curves, and the plant total
    S["q_max"] = [max(c["x"][-1] for c in gen[u]["turb_eff_curves"]) for u in UNITS]
    S["plant_q_max"] = S.groupby("plant")["q_max"].transform("sum")
''')
FEATURES_ALLPLANTS = physics(FEATURES_ALLPLANTS, '''GROUPS = {"base": g_base,''', '''def g_xplant(T, S):
    """What the LP and the MILP do in every plant, the same for all rows of a case hour: LP share of the plant power and
    MILP share of its units on at the hour, the same two as weekly means, and the LP margin of the first unit of the plant."""
    u = np.nan_to_num(T["MILPU"], nan=0.0)
    m, pf = T["LPM"], T["LPPF"]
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
    start = pd.DatetimeIndex(T["start"])
    past = raw["price"].rolling(14 * 24, min_periods=24).mean().reindex(start - pd.Timedelta(hours=1)).to_numpy(np.float32)
    q = np.quantile(P, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
    day = P.reshape(n, 7, 24)
    m = raw["topology"]["model"]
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


GROUPS = {"base": g_base,''')
FEATURES_ALLPLANTS = physics(FEATURES_ALLPLANTS, '''"milpq": g_milpq}''', '''"milpq": g_milpq, "xplant": g_xplant, "extra": g_extra}''')
LGBM_PARAMS_ALLPLANTS = physics(LGBM_PARAMS_MILPQN, '''"lpt", "milpq"]''', '''"lpt", "milpq", "xplant", "extra"]''')
LGBM_PARAMS_ALLPLANTS = physics(LGBM_PARAMS_ALLPLANTS, '''{"name": "two-stage LightGBM", "type": "level", "level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS},''', '''{"name": "two-stage LightGBM", "type": "level", "level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS, "skip_last": 17},    # without the 17 features of "extra"''')
TRAIN_ALLPLANTS = physics(TRAIN, """    model = make_model(cfg, names)
    ds = model.dataset(X_train, y_train)
""", """    k = len(names) - cfg.get("skip_last", 0)         # the groups are in order, so a model can leave out the last columns
    model = make_model(cfg, names[:k])
    ds = model.dataset(X_train[:, :k], y_train)
""")
TRAIN_ALLPLANTS = physics(TRAIN_ALLPLANTS, """model.predict(m, X_test)""", """model.predict(m, X_test[:, :k])""")
MODELS_ALLPLANTS = """The prediction is the average (in logit space) of two models:

1. LightGBM on one row per (case, unit, hour), on 260 features.
2. A two-stage model on 243 of these features, all except the group `extra`. Stage 1 (LightGBM) predicts the share of
   hours each unit is ON in the week. Stage 2 (LightGBM) is the hourly model with the 14 weekly predictions of the case
   added as features."""
FEATURE_ALLPLANTS_MD = FEATURE_MILPQ_MD + """
- `xplant`: what the LP and the MILP do in each of the 9 plants, the same on every row of a case hour
- `extra`: price statistics of the week and the 14 days before the case, head and run-of-river share of the unit"""

# The newest models: E0242, E0241 and E0250 with the LP hourly water value, the own gate and minimum volume, and the share of
# the week above the water value. The groups come last, so the network can use the first 198 columns of the same matrix.
FEATURES_LPZ = physics(FEATURES_ALLPLANTS, """GROUPS = {"base": g_base,""", '''def _rank_desc(x):
    """Rank of each hour inside the week, 0 = the highest value."""
    return H - 1 - x.argsort(-1).argsort(-1)


def g_lpz(T, S):
    """From the LP: the hourly water value that the margin implies, its weekly mean and spread, the rank of the hour's
    margin inside the week, the weekly means, and the power fraction smoothed and one hour before and after."""
    m, pf = T["LPM"], T["LPPF"]
    wv = T["P"][:, None, :] - m
    return [("lpz_wv", wv), ("lpz_wv_wk", wv.mean(-1, keepdims=True)), ("lpz_wv_std", wv.std(-1, keepdims=True)),
            ("lpz_m_rank", _rank_last(m)), ("lpz_m_wk", m.mean(-1, keepdims=True)), ("lpz_pf_wk", pf.mean(-1, keepdims=True)),
            ("lpz_pf_prev", np.concatenate([pf[..., :1], pf[..., :-1]], -1)),
            ("lpz_pf_next", np.concatenate([pf[..., 1:], pf[..., -1:]], -1))] + [(f"lpz_pf_r{w}", _roll_sum(pf, w) / w) for w in (3, 5, 13, 25)]


def g_constr2(T, S):
    """Minimum flow in the gate of the unit's own intake, absolute and against the plant's discharge, the distance to the
    minimum volume in hours of full discharge, and the r_Vest_Vassdraget deficit as a share of the week and over 24 h."""
    n = len(T["P"])
    own = np.zeros((n, NU, H), np.float32)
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


def g_pk(T, S):
    """Share of the week above the end water value of every plant, and the hours above the threshold minus the rank of the
    hour (positive = among the best hours), for the own intake and for the LP margin."""
    P = T["P"]
    wve = T["WV"][:, 7]
    out = [(f"pk_{p.replace(' ', '_')}", _c((P > wve[:, [RES.index(INTAKE[p])]]).mean(1))) for p in S["plant"].unique()]
    wv_in, _ = _wv_in_out(T, S)
    m = T["LPM"]
    return out + [("topk", _u((P[:, None, :] > wv_in[:, :, None]).sum(-1)) - _h(_rank_desc(P))),
                  ("topk_lp", _u((m > 0).sum(-1)) - _rank_desc(m))]


GROUPS = {"base": g_base,''')
FEATURES_LPZ = physics(FEATURES_LPZ, """"xplant": g_xplant, "extra": g_extra}""", """"xplant": g_xplant, "extra": g_extra, "lpz": g_lpz, "constr2": g_constr2, "pk": g_pk}""")
FEATURE_LPZ_MD = FEATURE_ALLPLANTS_MD + """
- `lpz`: the hourly water value that the LP margin implies, the rank of the margin in the week, the LP power smoothed in time
- `constr2`: minimum flow in the gate of the unit's own intake, distance to the minimum volume, the r_Vest_Vassdraget deficit
- `pk`: share of the week above the end water value of every plant, hours above the threshold minus the rank of the hour"""

_HEAD_LPZ = physics(LGBM_PARAMS_MILPQN, """"lpt", "milpq"]""", """"lpt", "milpq", "xplant", "extra", "lpz", "constr2", "pk"]""")
_GROUPS_LPZ = _HEAD_LPZ.split("LGBM_PARAMS =")[0]
_LGBM_LPZ = "LGBM_PARAMS =" + _HEAD_LPZ.split("LGBM_PARAMS =")[1].split("MODELS = [")[0]
_XGB_LPZ = XGB_PARAMS[XGB_PARAMS.index("XGB_PARAMS ="):XGB_PARAMS.index("MODELS = [")]
_MEMBERS_LPZ = {"lgbm": """{"name": "LightGBM", "type": "lgbm", "num_boost_round": 900, "categorical": ["unit_id"], "params": LGBM_PARAMS}""",
                "level": """{"name": "two-stage LightGBM", "type": "level", "level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS}""",
                "xgb": """{"name": "two-stage XGBoost", "type": "level", "level_base": "xgb", "num_boost_round": 800, "params": XGB_PARAMS}"""}
_TEXT_LPZ = {"lgbm": "LightGBM on one row per (case, unit, hour).",
             "level": """A two-stage LightGBM. Stage 1 (LightGBM) predicts the share of hours each unit is ON in the week. Stage 2 (LightGBM) is
   the hourly model with the 14 weekly predictions of the case added as features.""",
             "xgb": """A two-stage XGBoost. Stage 1 (LightGBM) predicts the share of hours each unit is ON in the week. Stage 2 (XGBoost) is the
   hourly model with the 14 weekly predictions of the case added as features."""}
_NAME_LPZ = {"lgbm": "LightGBM", "level": "two-stage LightGBM", "xgb": "two-stage XGBoost"}
MIXED_CLASS = (physics(LGBM_CLASS, """MODEL_CLASSES = {"lgbm": LGBM}\n""", "")
               + physics(XGB_CLASS, """MODEL_CLASSES = {"xgb": XGB}""", """MODEL_CLASSES = {"lgbm": LGBM, "xgb": XGB}""") + LEVEL_CLASS_DET)
TRAIN_NN_LPZ = """
standardize_in_place(X[:, :NN_FEATURES], n_train_rows)                # the trees are done with X
X_cases = X.reshape(n_train + n_test, NU, H, -1)[..., :NN_FEATURES]   # views, no copies
p_nn = 0.0
for seed in NN_SEEDS:
    p_nn = p_nn + fit_predict_unit_nn(X_cases[:n_train], raw["Y"], X_cases[n_train:], NN, seed) / len(NN_SEEDS)
    print(f"  unit NN, seed {seed} done, {time.time() - T0:.0f} s")
prob = (1 / (1 + np.exp(-((1 - NN_WEIGHT) * L + NN_WEIGHT * logit(p_nn))))).reshape(n_test, -1)
"""
RUN_NN_LPZ = """The trees run on the CPU and the network on one GPU. Install a CUDA build of PyTorch 2.14.1 (pytorch.org lists the pip
command for each CUDA version). We ran it on IDUN on one NVIDIA A100 (PyTorch 2.14.1, CUDA 13.0) with 4 CPU cores and 32 GB RAM:
about RUNTIME_E in total and at most MEMORY_E of memory, the network about 35 minutes of it. Most of the time is the MILP
(section 3). The MILP has no time limit and the trees use fixed seeds and 4 threads, so their part of the result does not depend
on the speed of the machine. Without a GPU the notebook still runs, but the network then takes far longer than the time limit."""


def candidate_lpz(exp, folder, members, cv, holdout, public, nn=False):
    """A candidate on the 288 features: an average in logit space of the tree models, and with nn=True the network at weight 0.1."""
    uses_xgb, uses_lgbm = "xgb" in members, any(m != "xgb" for m in members)
    params = _GROUPS_LPZ + (_LGBM_LPZ if uses_lgbm else "") + (_XGB_LPZ if uses_xgb else "")
    params += "MODELS = [\n" + "".join(f"    {_MEMBERS_LPZ[m]},\n" for m in members) + "]\n"
    params += "SEEDS = [0, 1, 2]       # every model is trained once per seed and the predictions are averaged\n"
    items = [_TEXT_LPZ[m] for m in members]
    names = [_NAME_LPZ[m] for m in members]
    if nn:
        params += """
# the unit network (section 5), on the 198 features up to "milpq"; its weight in the blend is NN_WEIGHT, the trees share the rest
NN = {"width": 256, "gru": 256, "layers": 2, "dropout": 0.2, "lr": 5e-4, "weight_decay": 1e-4, "epochs": 60,
      "batch_size": 8}
NN_FEATURES = 198
NN_SEEDS = [0, 1, 2]
NN_WEIGHT = 0.1
"""
        items.append("""A neural network on the first 198 features. It reads the features of a case as one 168-hour sequence per unit, so it
   sees the order of the hours and the 14 units of the case together.""")
    if len(items) == 1:
        models_md = "The final prediction comes from one model, trained on 288 features with 3 seeds that are averaged.\n\n" + items[0]
    else:
        models_md = "The prediction blends these models in logit space:\n\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))
        models_md += "\n\nThe tree models use 288 features and 3 seeds each."
        models_md += (" In logit space: 0.9 x (average of the tree models) + 0.1 x network. The network alone is weaker than the\ntrees, but its errors differ from theirs."
                      if nn else " They get equal weights.")
    section5 = None
    if uses_xgb and uses_lgbm:
        section5 = """
## 5. Models

`LGBM` and `XGB` are small wrappers around the two libraries. `LevelModel` is the two-stage model: it first predicts how many
hours each unit runs in the week and then adds these predictions as features to the hourly model.
"""
    elif uses_xgb:
        section5 = SECTION5_XGB
    joined = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    section6 = f"""
## 6. Train and predict

{joined} {'are' if len(names) > 1 else 'is'} trained on all 2,922 training cases with 3 seeds and averaged{' in logit space with equal weights' if len(names) > 1 else ''}.
"""
    run_md = (RUN_NN_LPZ.replace("RUNTIME_E", "RUNTIME_" + exp).replace("MEMORY_E", "MEMORY_" + exp) if nn
              else RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_" + exp).replace("16 GB", "MEMORY_" + exp).replace("REPEATED", ""))
    spec = dict(k=1, out=f"experiments/{exp}_{folder}/Short_notebook.ipynb",
                title=" + ".join(names + (["neural network"] if nn else [])) + " on LP and MILP features",
                models_md=models_md, cv=cv, holdout=holdout, public=public, run_md=run_md, params=params, nn=nn, milp=True, xgb=uses_xgb,
                lp_code=LP_MILPQN, features=FEATURES_LPZ, section3=SECTION3_MILPQ, feature_md=FEATURE_LPZ_MD,
                model_code=(MIXED_CLASS if uses_xgb and uses_lgbm else XGB_CLASS + LEVEL_CLASS_DET if uses_xgb else LGBM_CLASS + LEVEL_CLASS_DET),
                section6=section6, train=TRAIN_ONE)
    if section5:
        spec["section5"] = section5
    if nn:
        spec.update(train_nn=TRAIN_NN_LPZ, nn_md="""
The network sees the first 198 features, arranged as (case, unit, hour, feature). Each unit's week goes through a shared encoder
(convolutions over neighbouring hours and a bidirectional GRU over the whole week), and the mean over the 14 units is fed back so
the units of a plant can coordinate. Features are scaled with the mean and standard deviation of the training rows.
""", nn_train_md="""
The network is trained on the same cases with 3 seeds (60 epochs each) and gets weight 0.1 in the final blend.
""")
    return spec


# E0221: the first LP with dumped water priced, without head losses and without a MILP
_WATER_POTENTIAL = LP_MILP[LP_MILP.index("    def water_potential"):LP_MILP.index("        return {r: pot(r) for r in RES}, follow\n")] + "        return {r: pot(r) for r in RES}, follow\n"
LP_LPV = LP
LP_LPV = physics(LP_LPV, '''        """MW per m3/s for every unit: 9.81e-3 x head x best turbine efficiency x best generator efficiency, with the
        head from the start levels of the intake and outlet (V0: reservoir -> storage in Mm3)."""
        cg = {}
''', '''        """MW per m3/s for every unit and MWh per Mm3 for every plant: 9.81e-3 x head x best turbine efficiency x best generator
        efficiency, with the head from the start levels of the intake and outlet (V0: reservoir -> storage in Mm3)."""
        cg, ep = {}, {}
''')
LP_LPV = physics(LP_LPV, """            head = max(h_in - h_out, 1.0)
            for g in UNITS:
""", """            head = max(h_in - h_out, 1.0)
            best = 0.0
            for g in UNITS:
""")
LP_LPV = physics(LP_LPV, """                cg[g] = 9.81e-3 * head * eta
        return cg
""", """                cg[g] = 9.81e-3 * head * eta
                best = max(best, cg[g])
            ep[p] = best / M3S_H
        return cg, ep

""" + _WATER_POTENTIAL)
LP_LPV = physics(LP_LPV, """    cg = system.conversions(V0)
""", """    cg, ep = system.conversions(V0)
    wv_ratio = {g: ep[plant_of(g)] * M3S_H / cg[g] for g in UNITS}   # an MWh of a less efficient unit costs more water
""")
LP_LPV = physics(LP_LPV, """    rvi = {r: j for j, r in enumerate(rivers)}
    for h in range(H):
""", """    rvi = {r: j for j, r in enumerate(rivers)}
    # a river leaving a reservoir costs the water value it skips, so a plant cannot pass its water around the plant below
    pot, follow = system.water_potential(ep, wv_end)
    dump_cost = {}
    for rname in rivers:
        src = [u for u in system.up.get(rname, []) if system.kind[u] == "reservoir"]
        if src:
            dump_cost[rname] = max(0.0, pot[src[0]] - follow(rname)) * M3S_H
    for h in range(H):
""")
LP_LPV = physics(LP_LPV, """            c[ix("p", j, h)] = -P[h] + float(wv_end[RES.index(INTAKE[plant_of(g)])])
""", """            c[ix("p", j, h)] = -P[h] + float(wv_end[RES.index(INTAKE[plant_of(g)])]) * wv_ratio[g]
""")
LP_LPV = physics(LP_LPV, """            c[ix("f", j, h)] = _river_cost(rv)
""", """            c[ix("f", j, h)] = _river_cost(rv) + dump_cost.get(rname, 0.0)
""")
LP_LPV = physics(LP_LPV, """            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) - w).astype(np.float32)
""", """            marg[j] = (P - float(wv_end[RES.index(INTAKE[p])]) * wv_ratio[g] - w).astype(np.float32)
""")
SECTION3_LPV = physics(SECTION3_LP, """water value of the plant's intake reservoir.
""", """water value of the plant's intake reservoir. A river leaving a reservoir costs the water value it skips, so a plant cannot pass
its water around the plant below for free.
""")
FEATURES_LPV = FEATURES.replace("lpm", "lpv")
LGBM_PARAMS_LPV = physics(LGBM_PARAMS, '''"price_shape", "lpm"]''', '''"price_shape", "lpv"]''')
FEATURE_LPV_MD = "- `lpv`: the LP effective margin from section 3, and econ features over it"


def nn_203(weight, cv, holdout, public):
    """E0210 and E0210b: the two LightGBM models with the unit network E0203 (3 seeds) at the given weight."""
    params = physics(NN_PARAMS, """NN = {"width": 256, "gru": 256, "layers": 2, "dropout": 0.2, "lr": 5e-4, "weight_decay": 1e-4, "epochs": 60,
""", """NN = {"width": 192, "gru": 192, "layers": 2, "dropout": 0.15, "lr": 7e-4, "weight_decay": 1e-4, "epochs": 50,
""")
    params = physics(physics(params, "NN_SEEDS = [0]", "NN_SEEDS = [0, 1, 2]"), "NN_WEIGHT = 0.1", f"NN_WEIGHT = {weight}")
    tag = f"w{round(weight * 100)}"
    name = "E0210" if weight == 0.1 else "E0210b"
    run = physics(RUN_NN, "115 minutes in\ntotal", f"RUNTIME_{name} in\ntotal")
    run = physics(physics(run, "at most 16 GB", f"at most MEMORY_{name}"), ", the network about 10 minutes of it", "")
    return dict(k=2, out=f"experiments/E0210_blend_147_nn203/Short_notebook_{tag}.ipynb", title="LightGBM and a neural network",
                models_md=physics(MODELS_NN, "0.9 x (average of the two LightGBM models) + 0.1 x network", f"{1 - weight:.1f} x (average of the two LightGBM models) + {weight} x network"),
                cv=cv, holdout=holdout, public=public, run_md=run, params=params, nn=True,
                nn_train_md=f"\nThe network is trained on the same cases with 3 seeds (50 epochs each) and gets weight {weight} in the final blend.\n")


def only_lgbm(spec):
    """A candidate with the plain LightGBM alone has no use for the two-stage class."""
    return dict(spec, model_code=LGBM_CLASS + """

def make_model(cfg, names):
    return MODEL_CLASSES[cfg["type"]](cfg, names)
""", section5="""
## 5. Models

`LGBM` is a small wrapper around the LightGBM library.
""")


# E0274: the two-stage model does not use the group "extra", which sits in the middle of the matrix
TRAIN_NO_EXTRA = physics(TRAIN_ONE, """L = 0.0
for cfg in MODELS:
""", """def remove_columns_in_place(A, first, count, chunk=1_000_000):
    \"\"\"Moves the columns after the removed ones to the left, so no new memory is needed. The last count columns are then unused.\"\"\"
    for i in range(0, len(A), chunk):
        A[i:i + chunk, first:-count] = A[i:i + chunk, first + count:]


L = 0.0
for cfg in MODELS:
    if "drop_columns" in cfg:                        # the last model, so the others are done with these columns
        first, count = cfg["drop_columns"]
        print("  left out:", names[first], "to", names[first + count - 1])
        remove_columns_in_place(X, first, count)
        X_train, X_test = X_train[:, :-count], X_test[:, :-count]
        names = names[:first] + names[first + count:]
""")
_E0274 = candidate_lpz("E0274", "blend_266_267", ["lgbm", "level"], "0.99410", "0.99323", "0.99616")
_E0274["params"] = physics(_E0274["params"], """"level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS},
""", """"level_base": "lgbm", "num_boost_round": 900,
     "categorical": ["unit_id"], "params": LGBM_PARAMS, "drop_columns": (243, 17)},    # without the 17 features of "extra"
""")
_E0274["models_md"] = physics(_E0274["models_md"], "The tree models use 288 features and 3 seeds each.",
                              "LightGBM uses 288 features and the two-stage model 271 of them, all except the group `extra`. Each uses 3 seeds.")
_E0274["train"] = TRAIN_NO_EXTRA
# E0296: E0274 with the MILP stopped at a 1 % gap instead of 0.1 %. The slow cases spend their time proving the last
# 0.1 %, so this halves the MILP (experiments/E0293_milp_timing); the stop is still the same on every machine.
_E0296 = dict(_E0274, out="experiments/E0296_blend_294_295/Short_notebook.ipynb", cv="CV_E0296", holdout="HOLDOUT_E0296",
              public="PUBLIC_E0296", run_md=_E0274["run_md"].replace("RUNTIME_E0274", "RUNTIME_E0296").replace("MEMORY_E0274", "MEMORY_E0296"),
              lp_code=physics(LP_MILPQN, "MILP_GAP = 1e-3\n",
                              "MILP_GAP = 1e-2         # stop at a 1 % gap: half the time of 0.1 %, under 1 % of the schedule changes\n"))


# Models tried on the way to a hand-in, written next to their experiment; the hand-in notebooks are not touched
CANDIDATES = {
    "E0221": dict(k=1, out="experiments/E0221_blend_213_214/Short_notebook.ipynb", title="LightGBM on LP features",
                  models_md=MODELS_TREES, cv="0.99163", holdout="0.99192", public="0.99530",
                  run_md=physics(physics(RUN_CPU, "about 100 minutes", "about RUNTIME_E0221"), "16 GB", "MEMORY_E0221"),
                  params=LGBM_PARAMS_LPV, nn=False, lp_code=LP_LPV, features=FEATURES_LPV, section3=SECTION3_LPV, feature_md=FEATURE_LPV_MD),
    "E0210": nn_203(0.1, "0.98883", "0.99025", "0.99311"),
    "E0210b": nn_203(0.2, "0.98887", "0.99028", "0.99325"),
    "E0250": dict(k=1, out="experiments/E0250_xgb_level_xplant_extra/Short_notebook.ipynb", title="XGBoost on LP and MILP features",
                  models_md=physics(MODELS_XGB, "It is trained on the same 198 features as\nour other selected model, with 3 seeds that are averaged.",
                                    "It is trained on 260 features, with 3 seeds that are averaged."),
                  cv="0.99380", holdout="0.99291", public="0.99608",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0250").replace("16 GB", "MEMORY_E0250").replace("REPEATED", ""),
                  params=physics(XGB_PARAMS, '''"lpt", "milpq"]''', '''"lpt", "milpq", "xplant", "extra"]'''), nn=False, milp=True, xgb=True,
                  lp_code=LP_MILPQN, features=FEATURES_ALLPLANTS, section3=SECTION3_MILPQ, feature_md=FEATURE_ALLPLANTS_MD,
                  model_code=XGB_CLASS + LEVEL_CLASS_DET, section5=SECTION5_XGB, section6=SECTION6_XGB, train=TRAIN_ONE),
    "E0264": dict(k=1, out="experiments/E0264_blend_242_233/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=physics(MODELS_ALLPLANTS, "243 of these features, all except the group `extra`", "198 of these features, all except the groups `xplant` and `extra`"),
                  cv="0.99384", holdout="0.99325", public="0.99607",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0264").replace("16 GB", "MEMORY_E0264").replace("REPEATED", ""),
                  params=physics(LGBM_PARAMS_ALLPLANTS, '''"skip_last": 17},    # without the 17 features of "extra"''', '''"skip_last": 62},    # without the 62 features of "xplant" and "extra"'''),
                  nn=False, milp=True, lp_code=LP_MILPQN, features=FEATURES_ALLPLANTS, section3=SECTION3_MILPQ, feature_md=FEATURE_ALLPLANTS_MD,
                  model_code=LGBM_CLASS + LEVEL_CLASS_DET, train=TRAIN_ALLPLANTS),
    "E0266": only_lgbm(candidate_lpz("E0266", "lgbm_lpz_constr2_pk", ["lgbm"], "0.99403", "0.99330", "0.99611")),
    "E0274": _E0274,
    "E0296": _E0296,
    "E0276": candidate_lpz("E0276", "blend_266_270_nn247", ["lgbm", "xgb"], "0.99425", "0.99334", "0.99629", nn=True),
    "E0277": candidate_lpz("E0277", "blend_266_268_nn247", ["lgbm", "level"], "0.99421", "0.99336", "0.99628", nn=True),
    "E0272": candidate_lpz("E0272", "blend_266_270", ["lgbm", "xgb"], "0.99412", "0.99324", "0.99618"),
    # E0298: E0272 with the MILP at a 1 % gap, as E0296
    "E0298": dict(candidate_lpz("E0298", "blend_294_297", ["lgbm", "xgb"], "CV_E0298", "HOLDOUT_E0298", "PUBLIC_E0298"),
                  lp_code=_E0296["lp_code"]),
    "E0275": candidate_lpz("E0275", "blend_266_268_270", ["lgbm", "level", "xgb"], "0.99412", "0.99322", "0.99620"),
    "E0273": candidate_lpz("E0273", "blend_266_268", ["lgbm", "level"], "0.99409", "0.99324", "0.99617"),
    "E0270": candidate_lpz("E0270", "xgb_extra_lpz_constr2_pk", ["xgb"], "0.99395", "0.99299", "0.99615"),
    "E0246": dict(k=1, out="experiments/E0246_blend_242_241/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=MODELS_ALLPLANTS, cv="0.9939", holdout="0.9932", public="0.9961",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0246").replace("16 GB", "MEMORY_E0246").replace("REPEATED", ""),
                  params=LGBM_PARAMS_ALLPLANTS, nn=False, milp=True, lp_code=LP_MILPQN, features=FEATURES_ALLPLANTS,
                  section3=SECTION3_MILPQ, feature_md=FEATURE_ALLPLANTS_MD, model_code=LGBM_CLASS + LEVEL_CLASS_DET,
                  train=TRAIN_ALLPLANTS),
    "E0265": dict(k=1, out="experiments/E0265_blend_242_244/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=physics(MODELS_MILP, "the same 198 features", "the same 260 features"), cv="0.9939", holdout="0.9932", public="0.9961",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0265").replace("16 GB", "MEMORY_E0265").replace("REPEATED", ""),
                  params=physics(LGBM_PARAMS_MILPQN, '''"lpt", "milpq"]''', '''"lpt", "milpq", "xplant", "extra"]'''), nn=False, milp=True,
                  lp_code=LP_MILPQN, features=FEATURES_ALLPLANTS, section3=SECTION3_MILPQ, feature_md=FEATURE_ALLPLANTS_MD,
                  model_code=LGBM_CLASS + LEVEL_CLASS_DET),
    "E0224": dict(k=2, out="experiments/E0224_blend_219_220/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=MODELS_MILP, cv="0.9932", holdout="0.9929", public="0.9956",
                  run_md=RUN_MILP.replace("RUNTIME_MILP", "3.5 hours").replace("SPEARMAN_MILP", "0.9995"),
                  params=LGBM_PARAMS_MILP, nn=False, milp=True, lp_code=LP_MILP, features=FEATURES_MILP,
                  section3=SECTION3_MILP, feature_md=FEATURE_MILP_MD),
    "E0226": dict(k=1, out="experiments/E0226_blend_222_223/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=MODELS_MILP, cv="0.9937", holdout="0.9932", public="0.9960",
                  run_md=RUN_MILP.replace("RUNTIME_MILP", "5 hours").replace("SPEARMAN_MILP", "0.9994"),
                  params=LGBM_PARAMS_MILPQ, nn=False, milp=True, lp_code=LP_MILPQ, features=FEATURES_MILPQ,
                  section3=SECTION3_MILPQ, feature_md=FEATURE_MILPQ_MD),
    "E0235": dict(k=1, out="experiments/E0235_blend_232_233/Short_notebook.ipynb", title="LightGBM on LP and MILP features",
                  models_md=MODELS_MILP, cv="0.9937", holdout="0.9932", public="PUBLIC_E0235",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0235").replace("REPEATED", ""),
                  params=LGBM_PARAMS_MILPQN, nn=False, milp=True, lp_code=LP_MILPQN, features=FEATURES_MILPQ,
                  section3=SECTION3_MILPQ, feature_md=FEATURE_MILPQ_MD, model_code=LGBM_CLASS + LEVEL_CLASS_DET),
    "E0234": dict(k=2, out="experiments/E0234_xgb_level_lpt_milpqn/Short_notebook.ipynb", title="XGBoost on LP and MILP features",
                  models_md=MODELS_XGB, cv="CV_E0234", holdout="0.9927", public="PUBLIC_E0234",
                  run_md=RUN_MILPN.replace("RUNTIME_MILP", "RUNTIME_E0234").replace("REPEATED", ""),
                  params=XGB_PARAMS, nn=False, milp=True, xgb=True, lp_code=LP_MILPQN, features=FEATURES_MILPQ,
                  section3=SECTION3_MILPQ, feature_md=FEATURE_MILPQ_MD, model_code=XGB_CLASS + LEVEL_CLASS_DET,
                  section5=SECTION5_XGB, section6=SECTION6_XGB, train=TRAIN_ONE),
}


NOTEBOOKS = {
    1: dict(title="LightGBM", models_md=MODELS_TREES, cv="0.9884", holdout="0.9898", public="0.9928",
            run_md=RUN_CPU, params=LGBM_PARAMS, nn=False),
    2: dict(title="LightGBM and a neural network", models_md=MODELS_NN, cv="0.9889", holdout="0.9903",
            public="(not submitted yet)", run_md=RUN_NN, params=NN_PARAMS, nn=True),
}


def build(k, spec):
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(s):
        cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    md(HEADER.format(k=k, **spec))
    md("## 1. Setup and settings")
    setup = SETUP.format(torch_import="import torch\nimport torch.nn as nn\n" if spec["nn"] else "",
                         torch_setup=TORCH_SETUP if spec["nn"] else "")
    if spec.get("milp"):
        setup = setup.replace("from scipy.optimize import linprog", "from scipy.optimize import linprog, milp, LinearConstraint, Bounds")
    if spec.get("xgb"):
        setup = setup.replace("import lightgbm as lgb", "import lightgbm as lgb\nimport xgboost as xgb")
    code(setup)
    md("Features and model hyperparameters. How we chose them is described in sections 2 and 4 of the report.")
    code(spec["params"])

    md("""
## 2. Data

The labels and inputs of all cases. One case is one week (168 hours) starting at 00:00 UTC. `case_tensors` collects
the inputs of every case into arrays.
""")
    code(DATA)
    code(RUN)

    md(spec.get("section3", SECTION3_LP))
    code(spec.get("lp_code", LP))
    code(RUN_LP_MILP if spec.get("milp") else RUN_LP)

    md("""
## 4. Features

One row per (case, unit, hour). The features come in groups (`FEATURE_GROUPS` in section 1):

- `base`: unit, hour, day, price level and rank, the intake water value, price minus water value
- `wv_all`: price minus the water value of each of the 9 water value groups
- `econ`: features of the margin over the intake and outlet water value: how long the current run of hours with a
  positive (or negative) margin is, the margin summed over the run compared to the start cost, rolling and daily means
- `constraints`: minimum flows and volumes
- `mix`, `mix_econ`, `sys`, `sys_econ`, `sys_econ_hv`: margins over thresholds that mix two water values
- `vol_all`, `inflow_all`, `price_shape`: start storage, weekly inflow, shape of the price curve
FEATURE_MD
""".replace("FEATURE_MD", spec.get("feature_md", FEATURE_LP_MD)))
    code(spec.get("features", FEATURES))
    code(RUN_FEATURES)

    md(spec.get("section5", """
## 5. Models

`LGBM` is a small wrapper around the LightGBM library. `LevelModel` is the two-stage model: it first predicts how many
hours each unit runs in the week and then adds these predictions as features to the hourly model.
"""))
    code(spec.get("model_code", LGBM_CLASS + LEVEL_CLASS))
    if spec["nn"]:
        md(spec.get("nn_md", """
The network sees the same 193 features as the trees, arranged as (case, unit, hour, feature). Each unit's week goes
through a shared encoder (convolutions over neighbouring hours and a bidirectional GRU over the whole week), and the
mean over the 14 units is fed back so the units of a plant can coordinate. Features are scaled with the mean and
standard deviation of the training rows.
"""))
        code(NN_CLASS)

    md(spec.get("section6", """
## 6. Train and predict

Both LightGBM models are trained on all 2,922 training cases with 3 seeds each and averaged in logit space with equal
weights.
"""))
    code(spec.get("train", TRAIN))
    if spec["nn"]:
        md(spec.get("nn_train_md", """
The network is trained on the same cases with one seed (60 epochs) and gets weight 0.1 in the final blend.
"""))
        code(spec.get("train_nn", TRAIN_NN))
    else:
        code(PROB)
    code(WRITE)

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / spec.get("out", f"Short_notebook_{k}.ipynb")
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 1:                # python tools/build_short_notebooks.py E0224: one candidate only
        spec = dict(CANDIDATES[sys.argv[1]])
        build(spec.pop("k"), spec)
    else:
        for k, spec in NOTEBOOKS.items():
            build(k, spec)
