"""Solve and cache LP or MILP objective variants for all cases, before the fold jobs that read them start.

    python tools/analysis/build_lp_cache.py lpv milpv
"""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.features import unit_static, lp_variant, milp_variant, MILP_VARIANTS
from tools.run_exp import load_data

D = load_data(ROOT / "data")
unit_static(D["topology"])
for tag in sys.argv[1:]:
    t0 = time.time()
    a, pf = (milp_variant if tag in MILP_VARIANTS else lp_variant)(D["T"], tag)
    print(tag, a.shape, f"{time.time() - t0:.0f} s, NaN cases {int(np.isnan(a).any((1, 2)).sum())}", flush=True)
