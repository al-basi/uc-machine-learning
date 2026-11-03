"""Compares the MILP runs of tools/analysis/milp_no_limit.py with the 60 s cache: time per case, identical results, and the
level and AUC against the labels on dev cases. The results folder is an argument so it can be a local copy.
    python tools/analysis/milp_nolimit_compare.py <folder with nolimit_*> milpq [milpq_gap0.0001 ...]"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

folder = Path(sys.argv[1])
D = pd.read_pickle(ROOT / "cache/tensors.pkl")
Y = D["Y"].astype(np.int8)
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
caches = {}


def cache(tag):
    if tag not in caches:
        z = np.load(ROOT / f"cache/{tag}_v1.npz")
        caches[tag] = dict(u=z["u"], pf=z["pf"], status=z["status"])
    return caches[tag]


LM = np.load(ROOT / "cache/lpt_v1.npz")["m"]
for name in sys.argv[2:]:
    tag = name.split("_")[0]
    c = cache(tag)
    r = pd.read_json(folder / f"nolimit_{name}.jsonl", lines=True)
    r["hard"] = c["status"][r.i] != 0
    U = np.stack([np.load(folder / f"nolimit_{name}/{i}.npz")["u"] for i in r.i])
    PF = np.stack([np.load(folder / f"nolimit_{name}/{i}.npz")["pf"] for i in r.i])
    Uo, PFo = c["u"][r.i], c["pf"][r.i]
    r["same_u"] = (U == Uo).all((1, 2))
    r["same_pf"] = (PF == PFo).all((1, 2))
    r["du"] = np.abs(U - Uo).mean((1, 2))
    r["abs_gap"] = r.gap * r.fun.abs()
    print(f"\n{name}: {len(r)} cases, {int(r.hard.sum())} of {(c['status'] != 0).sum()} that hit the limit, status {r.status.value_counts().to_dict()}")
    for h, g in r.groupby("hard"):
        print(f"  {'hit the limit' if h else 'finished in 60 s':17s} n {len(g):4d}: wall median {g.wall.median():6.1f} s, p90 {g.wall.quantile(.9):6.0f}, max {g.wall.max():6.0f}; "
              f"cpu/wall {g.cpu.sum() / g.wall.sum():.2f}; nodes median {g.nodes.median():6.0f}; identical schedule {g.same_u.mean():.1%}, power {g.same_pf.mean():.1%}; mean |du| {g.du.mean():.4f}")
    print(f"  objective median {r.fun.abs().median():.0f} EUR, gap reached x objective: median {r.abs_gap.median():.0f} EUR; total wall {r.wall.sum() / 3600:.1f} h = {r.wall.sum() / 3600 / 4:.2f} h on 4 cores")
    train = r.i.to_numpy() < len(Y)
    dev = train & np.isin(yr[np.minimum(r.i, len(Y) - 1)], [2019, 2020, 2021])
    if dev.sum() < 20:
        continue
    ii = r.i.to_numpy()[dev]
    true = Y[ii]
    near = (np.abs(LM[ii]) < 2).mean(2) >= 0.15
    for label, S, F in (("60 s, gap 0.1 %", Uo[dev], PFo[dev]), (name, U[dev], PF[dev])):
        s = np.nan_to_num(S, nan=0.0)
        e = np.abs(s.mean(2) - true.mean(2))
        print(f"  dev {dev.sum():4d} cases, {label:18s} level MAE {e.mean():.4f} (near threshold {e[near].mean():.4f}, rest {e[~near].mean():.4f}); "
              f"hour accuracy {(s == true).mean():.4f}; AUC of the power fraction {roc_auc_score(true.ravel(), np.nan_to_num(F, nan=0.0).ravel()):.5f}")
