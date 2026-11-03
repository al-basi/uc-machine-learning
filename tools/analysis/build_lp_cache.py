"""Builds the cache of one LP variant over all cases, before the fold jobs that read it.
    python tools/analysis/build_lp_cache.py lpt4"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

sys.path.insert(0, str(ROOT / "tools"))
from run_exp import load_data  # noqa: E402
from src.features import lp_variant, unit_static  # noqa: E402

tag = sys.argv[1]
D = load_data(ROOT / "data")
unit_static(D["topology"])
t0 = time.time()
m, pf = lp_variant(D["T"], tag)
z = np.load(ROOT / f"cache/{tag}_v1.npz")
print(f"{tag}: {m.shape}, status {dict(zip(*np.unique(z['status'], return_counts=True)))}, NaN cases {int(np.isnan(m).any((1, 2)).sum())}, {time.time() - t0:.0f} s", flush=True)
