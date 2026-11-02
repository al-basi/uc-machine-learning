"""Standalone per-unit AUC of price minus candidate thresholds built from the end water values along each unit's cascade."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.data import UNITS, RES, plant_of
from src.train import micro_auc
from tools.run_exp import load_data
D = load_data(ROOT / "data")
Y = D["Y"].astype(np.int8); n, U, H = Y.shape
T = D["T"]; P = T["P"][:n].astype(np.float64); we = T["WV"][:n, 7].astype(np.float64); ws = T["WV"][:n, 0].astype(np.float64)
yr = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()
# reservoirs passed from intake to sea, main route through the plants
PATH = {"Hogga": ["Bandak"], "Tokke": ["Vinjevatn", "Bandak"], "Lio": ["Byrtevatn", "Bandak"],
        "Byrte": ["Botnedalsvatn", "Byrtevatn", "Bandak"], "Vinje": ["Vaamarvatn", "Vinjevatn", "Bandak"],
        "Haukeli": ["Vatjern", "Vinjevatn", "Bandak"], "Songa": ["Songavatn", "Totak", "Vinjevatn", "Bandak"],
        "Kjela": ["Foersvatn", "Hyljelihyl", "Vinjevatn", "Bandak"], "Vesle Kjela": ["Kjelavatn", "Foersvatn", "Hyljelihyl", "Vinjevatn", "Bandak"]}
YEARS = [(2015, 2018), (2019, 2019), (2020, 2020), (2021, 2021), (2022, 2022)]
print("periods", YEARS)
for u, g in enumerate(UNITS):
    path = [RES.index(r) for r in PATH[plant_of(g)]]
    w = we[:, path]
    forms = {"in": w[:, 0]}
    if w.shape[1] > 1:
        forms.update({"out": w[:, 1], "max(in,out)": w[:, :2].max(1), "min(in,out)": w[:, :2].min(1), "mean(in,out)": w[:, :2].mean(1),
                      "max(all)": w.max(1), "mean(all)": w.mean(1)})
    best = None
    print(g, PATH[plant_of(g)])
    for nm, thr in forms.items():
        s = P - thr[:, None]
        a = [micro_auc(Y[(yr >= lo) & (yr <= hi)][:, u:u + 1], s[(yr >= lo) & (yr <= hi)][:, None, :]) for lo, hi in YEARS]
        print(f"    {nm:14s} " + " ".join(f"{x:.3f}" for x in a))
