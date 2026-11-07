"""Logit blend (1 - W) x E0147 + W x NN: dev years, holdout and a reference test file.

    python tools/scratch/blend_scores.py <NN exp> <seeds, e.g. 0,1> <experiment folder of the blend> [--scores-only]"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.train import micro_auc
from tools.run_exp import load_data, find_exp
from tools.blend import logit, load

W, NN, SEEDS, EXP_DIR = 0.1, sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
D = load_data(ROOT / "data")
Y = D["Y"].reshape(len(D["Y"]), -1)
runs = D["train_cases"]["Run No"].to_numpy()
art = find_exp(NN) / "artifacts"
res = {}
for y in (2019, 2020, 2021, 2022):
    z = np.load(art / f"fold_{y}.npz")
    va = z["va"]
    nn = logit(z["pred"][SEEDS].astype(np.float64).mean(0))
    name = "holdout_pred.parquet" if y == 2022 else "oof.parquet"
    base = 0.5 * logit(load("E0140", name, runs[va])) + 0.5 * logit(load("E0141", name, runs[va]))
    yv = Y[va].ravel()
    res[y] = dict(base=micro_auc(yv, base.ravel()), nn=micro_auc(yv, nn.ravel()),
                  blend=micro_auc(yv, ((1 - W) * base + W * nn).ravel()))
    print(y, {k: round(v, 5) for k, v in res[y].items()}, flush=True)
dev = {k: np.mean([res[y][k] for y in (2019, 2020, 2021)]) for k in ("base", "nn", "blend")}
print("dev mean", {k: round(v, 5) for k, v in dev.items()})
if "--scores-only" in sys.argv:
    sys.exit()
# reference test predictions (the NN test_pred.parquet must exist)
t147 = pd.read_parquet(find_exp("E0147") / "artifacts" / "test_pred.parquet").set_index("Run No")
tnn = pd.read_parquet(art / "test_pred.parquet").set_index("Run No").loc[t147.index]
L = (1 - W) * logit(t147.to_numpy(np.float64)) + W * logit(tnn.to_numpy(np.float64))
sub = pd.DataFrame(1 / (1 + np.exp(-L)), columns=t147.columns, index=t147.index).reset_index()
out = ROOT / "experiments" / EXP_DIR / "artifacts"
out.mkdir(parents=True, exist_ok=True)
sub.to_csv(out / "submission_gpu_reference.csv", index=False, float_format="%.6f")
json.dump({"weight_nn": W, "nn_seeds": SEEDS, "folds": {str(y): r for y, r in res.items()}, "dev_mean": dev},
          open(out.parent / "metrics.json", "w"), indent=1)
print("wrote", out)
