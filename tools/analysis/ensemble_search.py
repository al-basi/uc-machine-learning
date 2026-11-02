"""Forward ensemble selection over every experiment that has OOF and holdout predictions, honest by leave-one-year-out:
for each dev year the members are picked on the other two dev years. 2022 only judges the result.

    python tools/analysis/ensemble_search.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.train import micro_auc
from tools.blend import logit
from tools.run_exp import load_data

D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); n, U, H = Y.shape
runs = D["train_cases"]["Run No"].to_numpy()
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
idx = {r: i for i, r in enumerate(runs)}
refo = None
M, names = {}, []
reg = pd.read_csv(ROOT / "experiments/registry.csv").set_index("exp_id")
for d in sorted((ROOT / "experiments").glob("E*_*")):
    e = d.name.split("_")[0]
    fo, fh = d / "artifacts/oof.parquet", d / "artifacts/holdout_pred.parquet"
    if not (fo.exists() and fh.exists()) or e not in reg.index or reg.loc[e].model_family == "blend":
        continue
    if not float(reg.loc[e].cv_mean) > 0.975:      # weak models cost memory and do not get picked
        continue
    o = pd.read_parquet(fo).set_index("Run No"); h = pd.read_parquet(fh).set_index("Run No")
    if len(o) != 1090 or len(h) != 365:
        continue
    if refo is None:
        refo, refh = o.index.to_numpy(), h.index.to_numpy()
    M[e] = (logit(o.loc[refo].to_numpy(np.float32)).astype(np.float32), logit(h.loc[refh].to_numpy(np.float32)).astype(np.float32))
    names.append(e)
print(len(names), "members:", names, flush=True)
io = np.array([idx[r] for r in refo]); ih = np.array([idx[r] for r in refh])
Yo, Yh = Y[io].reshape(len(io), -1), Y[ih].reshape(len(ih), -1)
yo = yr[io]
SUB = 7                                                           # score the selection on every 7th hour for speed


def auc_years(L, years):
    return np.mean([micro_auc(Yo[yo == y][:, ::SUB], L[yo == y][:, ::SUB]) for y in years])


def forward(years, start, steps=12):
    w = {m: 1 for m in start}
    cur = sum(M[m][0] for m in start)
    tot, best = len(start), auc_years(cur / len(start), years)
    for _ in range(steps):
        cands = [(auc_years((cur + M[e][0]) / (tot + 1), years), e) for e in names]
        sc, e = max(cands)
        if sc <= best + 1e-6:
            break
        best, cur, tot = sc, cur + M[e][0], tot + 1
        w[e] = w.get(e, 0) + 1
    return w


def blend(w, k):
    s = sum(w.values())
    return sum(c * M[m][k] for m, c in w.items()) / s


base = {"E0140": 1, "E0141": 1}
Lb = blend(base, 0)
print("E0147 base: dev", [round(micro_auc(Yo[yo == y], Lb[yo == y]), 5) for y in (2019, 2020, 2021)], "holdout", round(micro_auc(Yh, blend(base, 1)), 5), flush=True)
fold = {}
for y in (2019, 2020, 2021):
    w = forward([k for k in (2019, 2020, 2021) if k != y], list(base))
    L = blend(w, 0)
    fold[y] = micro_auc(Yo[yo == y], L[yo == y])
    print(f"picked without {y}: {w} -> {y} {fold[y]:.5f} (E0147 {micro_auc(Yo[yo == y], Lb[yo == y]):.5f})", flush=True)
print("honest LOYO dev", round(np.mean(list(fold.values())), 5))
w = forward([2019, 2020, 2021], list(base))
L = blend(w, 0)
print("final weights", w, "dev", round(np.mean([micro_auc(Yo[yo == y], L[yo == y]) for y in (2019, 2020, 2021)]), 5), "holdout", round(micro_auc(Yh, blend(w, 1)), 5))
# bias-variance view: mean pairwise logit correlation with the base
for e in names:
    print(e, reg.loc[e].model_family, round(float(reg.loc[e].cv_mean), 5), "corr with base", round(np.corrcoef(M[e][0][:, ::SUB].ravel(), Lb[:, ::SUB].ravel())[0, 1], 3), flush=True)
