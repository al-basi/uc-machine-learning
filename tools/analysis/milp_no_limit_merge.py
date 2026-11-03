"""Writes cache/<new>_v1.npz from the per-case results of tools/analysis/milp_no_limit.py, in the form milp_variant reads.
    python tools/analysis/milp_no_limit_merge.py milpq milpqn"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from tools.run_exp import load_data

tag, new = sys.argv[1:3]
key = pd.DatetimeIndex(load_data(ROOT / "data")["T"]["start"]).asi8
parts = [np.load(ROOT / "cache" / f"nolimit_{tag}" / f"{i}.npz") for i in range(len(key))]
u, pf = (np.stack([z[k] for z in parts]) for k in ("u", "pf"))
status = np.array([int(z["status"]) for z in parts])
old = np.load(ROOT / "cache" / f"{tag}_v1.npz")
assert (old["key"] == key).all()
same = (u == old["u"]).all((1, 2))
print(f"{new}: {len(key)} cases, status {dict(zip(*np.unique(status, return_counts=True)))}, schedule identical to the 60 s run in {same.sum()} cases; "
      f"of those that finished in 60 s {same[old['status'] == 0].sum()} of {(old['status'] == 0).sum()}")
np.savez_compressed(ROOT / "cache" / f"{new}_v1.npz", key=key, u=u, pf=pf, status=status)
