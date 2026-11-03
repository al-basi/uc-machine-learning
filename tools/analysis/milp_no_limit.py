"""Solves the MILP of every case without a time limit and logs time, nodes and gap per case, to see what the 60 s limit
costs. The cases that hit the limit go first. Finished cases are kept, so a stopped run continues where it stopped.
    python tools/analysis/milp_no_limit.py milpq [--proc 32] [--gap 1e-4] [--sample 200]
--sample solves that many random dev cases (2019-2021) only. Writes cache/nolimit_<tag>[_gap<gap>]/<case>.npz and .jsonl."""
import argparse
import json
import multiprocessing as mp
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import scipy.optimize as so
from src.features import MILP_VARIANTS
from src.shop_milp import System, solve_case
from tools.run_exp import load_data

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--proc", type=int, default=os.cpu_count())
ap.add_argument("--gap", type=float, default=1e-3)
ap.add_argument("--sample", type=int, default=0)
a = ap.parse_args()
name = f"nolimit_{a.tag}" + ("" if a.gap == 1e-3 else f"_gap{a.gap:g}")
OUT = ROOT / "cache" / name
LOG = ROOT / "cache" / f"{name}.jsonl"
D = load_data(ROOT / "data")
T = D["T"]
LAST = {}
_milp = so.milp


def logged_milp(*args, **k):
    r = _milp(*args, **k)
    LAST.update(fun=r.get("fun"), gap=r.get("mip_gap"), bound=r.get("mip_dual_bound"), nodes=r.get("mip_node_count"))
    return r


so.milp = logged_milp                                # solve_case imports milp when it is called
SYS = System(D["topology"])


def work(i):
    t0, c0 = time.time(), time.process_time()
    u, pf, st = solve_case(SYS, T, i, time_limit=None, gap=a.gap, **MILP_VARIANTS[a.tag])
    np.savez_compressed(OUT / f"{i}.npz", u=u, pf=pf, status=st)
    info = {k: None if v is None else float(v) for k, v in LAST.items()}
    return dict(i=int(i), status=int(st), wall=time.time() - t0, cpu=time.process_time() - c0, host=socket.gethostname(), **info)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    old = np.load(ROOT / "cache" / f"{a.tag}_v1.npz")["status"]
    done = {json.loads(line)["i"] for line in open(LOG)} if LOG.exists() else set()
    cases = np.argsort(old == 0, kind="stable")
    if a.sample:
        yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
        dev = np.flatnonzero((yr >= 2019) & (yr <= 2021))
        cases = np.random.default_rng(0).choice(dev, a.sample, replace=False)
    todo = [int(i) for i in cases if int(i) not in done]
    print(f"{name}: {len(todo)} cases to solve, {len(done)} done, {(old != 0).sum()} hit the limit before, {a.proc} processes", flush=True)
    with mp.get_context("fork").Pool(a.proc) as pool, open(LOG, "a") as f:
        for r in pool.imap_unordered(work, todo, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
    print("all cases solved", flush=True)
