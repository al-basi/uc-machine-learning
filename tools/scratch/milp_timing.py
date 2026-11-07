"""Time every milpqn MILP case (the 7.4 h part of E0274) on its own, to see how well 4 workers can share the cases.

    python tools/scratch/milp_timing.py [n_jobs]

Each case is one task (no chunks), so the per-case times do not depend on the order. Writes
experiments/E0293_milp_timing/cases.csv (case, start, seconds, status, nodes, gap) and compares u with
cache/milpqn_v1.npz when it holds the same cases, to check that the result of a case does not depend on how the cases
are scheduled.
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
LAST = {}


def one(i, Ti, topology):
    """Solve case i, given as a one-case slice Ti of the tensors (so the full tensors are not sent with every task)."""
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
    t = time.perf_counter()
    u, pf, st = solve_case(LAST["sys"], Ti, 0, **{"time_limit": 60.0, "gap": 1e-3, **F.MILP_VARIANTS["milpqn"]})
    sec = time.perf_counter() - t
    r = LAST["res"]
    return i, sec, st, getattr(r, "mip_node_count", -1), getattr(r, "mip_gap", np.nan), u


KEYS = ("VOL", "P", "WV", "INF", "MINF", "MINV")


def main():
    from joblib import Parallel, delayed
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    raw = load_raw(Path(os.environ.get("UC_DATA_DIR", "data")))
    tr = case_tensors(raw, raw["train_cases"]["starttime"])
    te = case_tensors(raw, raw["test_cases"]["starttime"])
    T = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True)) for k in tr}
    F.unit_static(raw["topology"])
    n = int(os.environ.get("N_CASES", len(T["start"])))   # N_CASES: a quick test on the first cases
    print("cases", n, flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, batch_size=1, verbose=5)(delayed(one)(i, {k: T[k][i:i + 1] for k in KEYS}, raw["topology"]) for i in range(n))
    print(f"wall {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r[:5] for r in res], columns=["case", "seconds", "status", "nodes", "gap"])
    df["start"] = pd.DatetimeIndex(T["start"])[:n].astype(str)
    df.to_csv(OUT / "cases.csv", index=False)
    u = np.stack([r[5] for r in res])
    path = ROOT / "cache" / "milpqn_v1.npz"
    if path.exists():
        z = np.load(path)
        key = pd.DatetimeIndex(T["start"]).asi8
        if len(z["key"]) == n and (z["key"] == key).all():
            same = np.array_equal(np.nan_to_num(z["u"], nan=-1), np.nan_to_num(u, nan=-1))
            print("u identical to cache:", same, "cases differing:",
                  int((np.nan_to_num(z["u"], nan=-1) != np.nan_to_num(u, nan=-1)).any(axis=(1, 2)).sum()))
    s = df["seconds"].to_numpy()
    print(df["seconds"].describe(percentiles=[.5, .9, .99, .999]).to_string())
    print("sum of case seconds / 4 =", s.sum() / 4 / 3600, "h")
    # the notebook's schedule: 64 contiguous chunks handed to 4 workers in order, vs one case at a time
    for name, tasks in [("64 chunks", [s[c].sum() for c in np.array_split(np.arange(n), 64)]),
                        ("per case", list(s)), ("per case, longest first", sorted(s, reverse=True))]:
        w = np.zeros(4)
        for x in tasks:
            w[w.argmin()] += x
        print(f"{name:26s} makespan on 4 workers {w.max() / 3600:.2f} h")


if __name__ == "__main__":
    main()
