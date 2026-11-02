"""Why the LP misses Lio: month table of truth vs LP level with the drivers, plus simple threshold forms.
2022 is kept out.

    python tools/analysis/lio_look.py [every_nth] [unit]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data import UNITS, RES, MINF_COLS, MINV_COLS, INFLOW_COLS, INTAKE, plant_of
from src.shop_milp import solve_cases
from tools.run_exp import load_data

step = int(sys.argv[1]) if len(sys.argv) > 1 else 3
unit = sys.argv[2] if len(sys.argv) > 2 else "Lio_G1"
D = load_data(ROOT / "data")
Y, T = D["Y"].astype(np.int8), D["T"]
start = pd.DatetimeIndex(D["train_cases"]["starttime"])
idx = np.flatnonzero(start.year <= 2021)[::step]
u = UNITS.index(unit)
p = plant_of(unit)
rin = INTAKE[p]
print(unit, "plant", p, "intake", rin, "MINF", MINF_COLS, "MINV", MINV_COLS, flush=True)
m, pf, st = solve_cases(D["topology"], T, idx, lp=True, dump="value")
m = np.nan_to_num(m, nan=-1e3)
s = start[idx]
yy = Y[idx, u]
R = RES.index
PP = T["P"][idx].astype(float)
WV = T["WV"][idx, 7]
VOL0 = T["VOL"][idx, 0]
INF = T["INF"][idx]
MINF = T["MINF"][idx]
MINV = T["MINV"][idx]
topo = D["topology"]["model"]["reservoir"]
rows = []
for j in range(len(idx)):
    rows.append(dict(ym=s[j].strftime("%Y-%m"), y=yy[j].mean(), lp=(pf[j, u] > 1e-3).mean(), lpm=m[j, u].mean(), P=PP[j].mean(),
                     wv_in=WV[j, R(rin)], wv_bandak=WV[j, R("Bandak")], wv_botn=WV[j, R("Botnedalsvatn")],
                     vin=VOL0[j, R(rin)] / topo[rin]["max_vol"], vband=VOL0[j, R("Bandak")] / topo["Bandak"]["max_vol"],
                     minf_vest=MINF[j][:, MINF_COLS.index("r_Vest_Vassdraget")].mean() if "r_Vest_Vassdraget" in MINF_COLS else np.nan,
                     inf_in=INF[j][:, INFLOW_COLS.index(rin)].mean() if rin in INFLOW_COLS else np.nan,
                     auc=roc_auc_score(yy[j], m[j, u]) if 0 < yy[j].mean() < 1 else np.nan))
d = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(d[d.ym >= "2019"].groupby("ym").mean(numeric_only=True).round(3).to_string())
yrs = s.year.to_numpy()
print("\nyear AUC of forms (hourly, all cases of the year)")
forms = {"lp margin": m[:, u],
         "P-wv_in": PP - WV[:, R(rin)][:, None],
         "P-wv_bandak": PP - WV[:, R("Bandak")][:, None],
         "P-mean(in,bandak)": PP - 0.5 * (WV[:, R(rin)] + WV[:, R("Bandak")])[:, None],
         "P-max(in,bandak)": PP - np.maximum(WV[:, R(rin)], WV[:, R("Bandak")])[:, None],
         "P-min(in,bandak)": PP - np.minimum(WV[:, R(rin)], WV[:, R("Bandak")])[:, None]}
for name, f in forms.items():
    print(f"  {name:22s}", " ".join(f"{y}:{roc_auc_score(yy[yrs == y].ravel(), f[yrs == y].ravel()):.3f}" for y in (2016, 2017, 2018, 2019, 2020, 2021)))
