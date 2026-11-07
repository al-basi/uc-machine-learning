"""Gain of (1 - w) x E0147 + w x NN (one seed) per year, for a grid of w."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.train import micro_auc
from tools.run_exp import load_data, find_exp
from tools.blend import logit, load

nn_exp, seed = sys.argv[1], int(sys.argv[2])
D = load_data(ROOT / "data")
Y = D["Y"].reshape(len(D["Y"]), -1)
runs = D["train_cases"]["Run No"].to_numpy()
art = find_exp(nn_exp) / "artifacts"
W = (0.1, 0.15, 0.2, 0.25, 0.3)
print("year  nn_alone  " + "  ".join(f"w={w}" for w in W))
for y in (2019, 2020, 2021, 2022):
    z = np.load(art / f"fold_{y}.npz")
    va = z["va"]
    nn = logit(z["pred"][seed].astype(np.float64))
    name = "holdout_pred.parquet" if y == 2022 else "oof.parquet"
    base = 0.5 * logit(load("E0140", name, runs[va])) + 0.5 * logit(load("E0141", name, runs[va]))
    yv = Y[va].ravel()
    b0 = micro_auc(yv, base.ravel())
    print(y, f"{micro_auc(yv, nn.ravel()):.5f}", "  ".join(f"{micro_auc(yv, ((1 - w) * base + w * nn).ravel()) - b0:+.5f}" for w in W), flush=True)
