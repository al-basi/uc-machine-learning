"""Solve one MILP variant (src/features.py MILP_VARIANTS) for every train and test case and write its cache, on all cores,
so the fold jobs of an experiment that uses it do not all solve it at once.

    python tools/scratch/build_milp_cache.py milpqg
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

tag = sys.argv[1]
raw = load_raw(Path(os.environ.get("UC_DATA_DIR", "data")))
tr = case_tensors(raw, raw["train_cases"]["starttime"])
te = case_tensors(raw, raw["test_cases"]["starttime"])
T = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True)) for k in tr}
F.unit_static(raw["topology"])
t0 = time.time()
u, pf = F.milp_variant(T, tag)
print(tag, "cases", len(u), f"{time.time() - t0:.0f}s", "cache", Path(f"cache/{tag}_v1.npz").exists())
