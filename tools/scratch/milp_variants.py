"""Cheaper settings for the milpqn MILP: time and how much the schedule changes, on the slow cases and a random sample.

    python tools/scratch/milp_variants.py [n_jobs]

Reads experiments/E0293_milp_timing/cases.csv (the time of every case with the E0274 settings) and cache/milpqn_v1.npz
(their schedules). Takes every case over 60 s and 200 random others, solves them with each variant below, and writes
experiments/E0293_milp_timing/variants.csv (variant, case, seconds, nodes, unit-hours that differ from the cache).
All variants are deterministic: a gap or a node limit stops at the same point on every machine.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from src.data import load_raw, case_tensors  # noqa: E402
from src import features as F  # noqa: E402

OUT = ROOT / "experiments" / "E0293_milp_timing"
KEYS = ("VOL", "P", "WV", "INF", "MINF", "MINV")
VARIANTS = {"gap5e-3": dict(gap=5e-3), "gap1e-2": dict(gap=1e-2), "gap2e-2": dict(gap=2e-2),
            "nodes50": dict(node_limit=50), "nodes10": dict(node_limit=10)}
LAST = {}


def one(name, i, Ti, topology):
    import scipy.optimize as so
    from src.shop_milp import System, solve_case
    if "milp" not in LAST:
        F.unit_static(topology)
        LAST["milp"] = so.milp

        def milp(*a, **k):
            r = LAST["milp"](*a, **k)
            LAST["res"] = r
            return r
        so.milp = milp
        LAST["sys"] = System(F.TOPO)
    kw = {"time_limit": 60.0, "gap": 1e-3, **F.MILP_VARIANTS["milpqn"], **VARIANTS[name]}
    t = time.perf_counter()
    u, pf, st = solve_case(LAST["sys"], Ti, 0, **kw)
    return name, i, time.perf_counter() - t, st, getattr(LAST["res"], "mip_node_count", -1), u


def main():
    from joblib import Parallel, delayed
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    cases = pd.read_csv(OUT / "cases.csv")
    rng = np.random.default_rng(0)
    slow = cases.loc[cases.seconds > 60, "case"].to_numpy()
    rest = rng.choice(cases.loc[cases.seconds <= 60, "case"].to_numpy(), 200, replace=False)
    pick = np.sort(np.r_[slow, rest])
    raw = load_raw(Path(os.environ.get("UC_DATA_DIR", "data")))
    tr = case_tensors(raw, raw["train_cases"]["starttime"])
    te = case_tensors(raw, raw["test_cases"]["starttime"])
    T = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True)) for k in tr}
    z = np.load(ROOT / "cache" / "milpqn_v1.npz")
    assert (z["key"] == pd.DatetimeIndex(T["start"]).asi8).all()
    base = np.nan_to_num(z["u"], nan=-1)
    print("cases", len(pick), "slow", len(slow), flush=True)
    # the slowest cases first, so the workers do not wait for them at the end
    order = pick[np.argsort(-cases.set_index("case").loc[pick, "seconds"].to_numpy())]
    tasks = [(v, i) for i in order for v in VARIANTS]
    res = Parallel(n_jobs=n_jobs, batch_size=1, verbose=5)(
        delayed(one)(v, i, {k: T[k][i:i + 1] for k in KEYS}, raw["topology"]) for v, i in tasks)
    rows = []
    for name, i, sec, st, nodes, u in res:
        diff = int((np.nan_to_num(u, nan=-1) != base[i]).sum())
        rows.append((name, i, sec, st, nodes, diff))
    df = pd.DataFrame(rows, columns=["variant", "case", "seconds", "status", "nodes", "diff_unit_hours"])
    df.to_csv(OUT / "variants.csv", index=False)
    base_s = cases.set_index("case").seconds
    for name, g in df.groupby("variant"):
        g = g.set_index("case")
        bs = base_s.loc[g.index]
        is_slow = bs > 60
        # the time over all 3647 cases: the slow cases are all here, the others are a sample of 200 out of the rest
        n_rest = (base_s <= 60).sum()
        est = g.seconds[is_slow].sum() + g.seconds[~is_slow].mean() * n_rest
        print(f"{name:9s} time {est / base_s.sum():.1%} of now | cases changed {(g.diff_unit_hours > 0).mean():.1%} "
              f"(slow {(g.diff_unit_hours[is_slow] > 0).mean():.1%}) | unit-hours changed "
              f"{g.diff_unit_hours.sum() / (len(g) * 14 * 168):.3%}")


if __name__ == "__main__":
    main()
