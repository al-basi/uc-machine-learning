"""Blend gain of E0147 + w x unit NN for different numbers of NN seeds (dev years and holdout)."""
import sys
from itertools import combinations
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.train import micro_auc
from tools.run_exp import load_data, find_exp
from tools.blend import logit, load

D = load_data(ROOT / "data")
Y = D["Y"].reshape(len(D["Y"]), -1)
runs = D["train_cases"]["Run No"].to_numpy()
for nn in sys.argv[1:]:
    art = find_exp(nn) / "artifacts"
    print(nn)
    for y in (2019, 2020, 2021, 2022):
        z = np.load(art / f"fold_{y}.npz")
        va, P = z["va"], z["pred"].astype(np.float64)
        name = "holdout_pred.parquet" if y == 2022 else "oof.parquet"
        base = 0.5 * logit(load("E0140", name, runs[va])) + 0.5 * logit(load("E0141", name, runs[va]))
        yv = Y[va]
        b0 = micro_auc(yv.ravel(), base.ravel())
        row = [f"  {y} base {b0:.5f}"]
        for k in (1, 2, 3):
            subs = list(combinations(range(len(P)), k))
            for w in (0.1, 0.2):
                g = np.mean([micro_auc(yv.ravel(), ((1 - w) * base + w * logit(P[list(s)].mean(0))).ravel()) - b0
                             for s in subs])
                row.append(f"{k}s w{w}: {g:+.5f}")
        print(" | ".join(row), flush=True)
