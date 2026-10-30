"""Write Report.ipynb (the long notebook / report) at the repo root and execute it so the outputs are saved.

    python tools/build_report.py [--no-exec]

Sections follow the grading checklist (EDA items, feature engineering, predictor types, model interpretation).
The report reads the raw data in data/, experiments/registry.csv, the LP margin cache cache/lpm_v1.npz (written by
src/shop_milp.py via tools/milp_cache.py) and the interpretation outputs in experiments/E0140_lgbm103_lpm/interpret/
(tools/interpret.py E0140). Graders do not run it; the saved outputs are the report.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent

CELLS = []


def md(s):
    CELLS.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    CELLS.append(nbf.v4.new_code_cell(s.strip("\n")))


md("""
# Predicting SHOP unit commitment in the Tokke-Vinje system

**TDT4173 Modern Machine Learning, course project report.**
Team: `[<group nr>] <team name>`, `<full names>`, `<student IDs>` *(TODO: fill in)*

**Task.** For every one-week case (168 hours) predict, for each of the 14 generating units, the probability that the
hydropower scheduling tool SHOP switches the unit on. Metric: ROC AUC over all case x unit x hour cells.

**Result.** Validation years 2019-2021: AUC 0.988. Untouched year 2022: 0.990. Public leaderboard: 0.993.
The two selected submissions are reproduced by `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb`.

**Contents.** 1 Exploratory data analysis, 2 Feature engineering, 3 Models (predictor types), 4 Hyperparameters,
5 Model interpretation, 6 Final models and selection, 7 What did not work.
""")

code("""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
DATA = Path("data")
UNITS = ["Hogga_G1", "Tokke_G1", "Tokke_G2", "Tokke_G3", "Tokke_G4", "Lio_G1", "Byrte_G1", "Vinje_G1", "Vinje_G2",
         "Vinje_G3", "Haukeli_G1", "Songa_G1", "Kjela_G1", "Vesle Kjela_G1"]
INTAKE = {"Hogga": "Bandak", "Tokke": "Vinjevatn", "Lio": "Byrtevatn", "Byrte": "Botnedalsvatn", "Vinje": "Vaamarvatn",
          "Haukeli": "Vatjern", "Songa": "Songavatn", "Kjela": "Foersvatn", "Vesle Kjela": "Kjelavatn"}
plant = lambda u: u.rsplit("_", 1)[0]
H = 168

uc = pd.read_csv(DATA / "kernel/Unit_commitment_decisions.csv")
uc["starttime"] = pd.to_datetime(uc["starttime"], utc=True)
Y = uc[[c for c in uc.columns if c.startswith("result_committed_")]].to_numpy(np.int8).reshape(len(uc), 14, H)
year = uc.starttime.dt.year.to_numpy()
start = pd.DatetimeIndex(uc.starttime)
price = pd.read_csv(DATA / "kernel/Historical_day_ahead_price_2015_2025.csv", index_col=0, parse_dates=True).iloc[:, 0]
price = price.resample("h").mean()
wv = pd.read_csv(DATA / "kernel/Synthetic_water_value_2015_2024.csv", index_col=0, parse_dates=True)
vol = pd.read_csv(DATA / "kernel/Historical_volume_2015_2024.csv", index_col=0, parse_dates=True)
hours = start.repeat(H) + pd.to_timedelta(np.tile(np.arange(H), len(start)), unit="h")
P = price.reindex(hours).to_numpy().reshape(-1, H)                              # hourly price of each case
WV_END = wv.reindex(start.normalize() + pd.Timedelta(days=7))                   # water value at the end of the week
margin = lambda u: P - WV_END[INTAKE[plant(u)]].to_numpy()[:, None]             # price - intake water value
print(f"{len(uc)} training cases, {start.min():%Y-%m-%d} to {start.max():%Y-%m-%d}; "
      f"{Y.size / 1e6:.1f} M labelled cells; ON share {Y.mean():.3f}")
""")

# ---------------------------------------------------------------- 1 EDA
md("""
## 1. Exploratory data analysis

### 1.1 Domain knowledge

* The labels are planned on/off decisions from **SHOP**, SINTEF's short-term hydropower scheduling tool, for the
  Tokke-Vinje watercourse (17 reservoirs, 9 plants, 14 units).
* SHOP maximises income from selling power minus the value of the water used. Water left in a reservoir at the end of
  the week is valued by its **water value** (EUR/MWh). So a unit should run when the price is above the water value of
  the water it uses, adjusted for start/stop costs and for what happens downstream.
* SHOP decides unit commitment in "full" iterations, either with binary variables (MIP) or with relaxed variables
  plus a heuristic (`gen_turn_off_limit`: a unit counts as ON if it uses at least half of its minimum discharge).
  The course introduction describes the ML task as predicting these binary decisions; SINTEF has published neural
  networks for the same problem (Barjaktarevic, Kong, Yang and Naversen, 2026).
* Sources: SHOP documentation (docs.shop.sintef.energy: generator object, `set code`, `set universal_mip`), the course
  introduction slides and the dataset description.

The river system (intake -> plant -> outlet), from the topology file:
""")

code("""
OUTLET = {"Hogga": "sea", "Tokke": "Bandak", "Lio": "river -> Bandak", "Byrte": "Byrtevatn", "Vinje": "Vinjevatn",
          "Haukeli": "Vinjevatn", "Songa": "Totak", "Kjela": "Hyljelihyl", "Vesle Kjela": "Foersvatn"}
pd.DataFrame([{"plant": p, "units": sum(plant(u) == p for u in UNITS), "intake reservoir": INTAKE[p],
               "outlet": OUTLET[p]} for p in INTAKE]).set_index("plant")
""")

md("""
### 1.2 Is the data intuitive?

If the domain rule holds, the share of hours ON should jump from 0 to 1 where the price crosses the water value of
the unit's intake reservoir. It does for most units. For **Vinje** and **Haukeli** (and partly Tokke) the curve is
much flatter: their decision depends on more than their own reservoir. Both discharge into Vinjevatn, a small lake
(9 Mm3) right above Tokke.
""")

code("""
bins = np.linspace(-40, 40, 33)
fig, ax = plt.subplots(figsize=(8, 4.4))
for u in ["Byrte_G1", "Songa_G1", "Tokke_G1", "Hogga_G1", "Vinje_G1", "Haukeli_G1"]:
    m, y = margin(u).ravel(), Y[:, UNITS.index(u)].ravel()
    idx = np.digitize(m, bins)
    rate = [y[idx == b].mean() if (idx == b).sum() > 200 else np.nan for b in range(1, len(bins))]
    ax.plot((bins[1:] + bins[:-1]) / 2, rate, label=f"{u} (AUC {roc_auc_score(y, m):.3f})")
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("price - end water value of the intake reservoir (EUR/MWh)")
ax.set_ylabel("share of hours ON")
ax.set_title("Units run when the price is above their water value")
ax.legend(fontsize=7.5)
plt.tight_layout()
plt.show()
""")

md("""
### 1.3 How the data was generated

* Each case is one SHOP run of 168 hours; a new case starts every day, so **consecutive cases share 144 of 168 hours**.
  A random train/validation split would leak, so we validate on whole years with a 7-day gap (purged year folds:
  validation 2019, 2020, 2021; 2022 kept as a final holdout).
* Inputs per case: hourly prices, hourly inflows, storage at the start, water values at the start and end of the week,
  minimum flow and volume constraints. The storage file is the **realised** history, not SHOP's plan (reality
  differs from the plan), so the change of a plant's intake storage during the week only partly reflects how much the
  plant was planned to run:
""")

code("""
rows = []
for p in ["Tokke", "Vinje", "Hogga", "Kjela"]:
    r = INTAKE[p]
    v0 = vol[r].reindex(start.normalize()).to_numpy()
    v7 = vol[r].reindex(start.normalize() + pd.Timedelta(days=7)).to_numpy()
    on = Y[:, [i for i, u in enumerate(UNITS) if plant(u) == p]].mean((1, 2))
    ok = ~np.isnan(v0 + v7)
    rows.append({"plant": p, "intake": r,
                 "corr(storage change in the week, share ON)": np.corrcoef(v7[ok] - v0[ok], on[ok])[0, 1]})
pd.DataFrame(rows).set_index("plant").round(2)
""")

md("""
### 1.4 Individual features

The target is balanced overall (52 % ON) but differs a lot by unit and by year. Prices changed regime over the period:
very low in 2020, very high in 2022. Any model must work across these regimes.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
on = pd.DataFrame({y: Y[year == y].mean((0, 2)) for y in np.unique(year)}, index=UNITS)
im = axes[0].imshow(on.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
axes[0].set_xticks(range(on.shape[1]), on.columns)
axes[0].set_yticks(range(14), UNITS)
axes[0].grid(False)
for i in range(14):
    for j in range(on.shape[1]):
        axes[0].text(j, i, f"{on.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="w" if on.values[i, j] < 0.5 else "k")
axes[0].set_title("Share of hours ON, per unit and year")
fig.colorbar(im, ax=axes[0], fraction=0.03)
axes[1].plot(price["2015":"2022"].resample("MS").mean(), lw=1.6, color="k", label="price")
for r in ["Vinjevatn", "Bandak"]:
    axes[1].plot(wv.loc["2015":"2022", r].resample("MS").mean(), lw=1.0, label=f"water value {r}")
axes[1].set_ylabel("EUR/MWh (monthly mean)")
axes[1].set_title("Price and water values over time")
axes[1].legend(fontsize=7.5)
fig.tight_layout()
plt.show()
""")

md("""
### 1.5 Pairs and groups of features

**Which water value does each unit follow?** Single-feature AUC of price minus the end water value of each reservoir
group (bold = the unit's own intake; Vinje's intake Vaamarvatn has the Totak water value). Most units follow their own intake, but Vinje follows the lake *below* it
(Vinjevatn) better than its own intake, and Tokke and Haukeli sit between two reservoirs. This led to the "mixed
threshold" features in section 2.
""")

code("""
GROUPS = ["Kjelavatn", "Foersvatn", "Totak", "Botnedalsvatn", "Songavatn", "Vatjern", "Vinjevatn", "Bandak", "Byrtevatn"]
sub = np.random.default_rng(0).choice(len(uc), 800, replace=False)
A = pd.DataFrame({r: [roc_auc_score(Y[sub, k].ravel(), (P[sub] - WV_END[r].to_numpy()[sub, None]).ravel())
                      for k in range(14)] for r in GROUPS}, index=UNITS)
fig, ax = plt.subplots(figsize=(9, 5.5))
im = ax.imshow(A.values, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
ax.set_xticks(range(len(GROUPS)), GROUPS, rotation=40, ha="right")
ax.set_yticks(range(14), UNITS)
ax.grid(False)
for i in range(14):
    for j in range(len(GROUPS)):
        ax.text(j, i, f"{A.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                fontweight="bold" if GROUPS[j] == {"Vaamarvatn": "Totak"}.get(INTAKE[plant(UNITS[i])], INTAKE[plant(UNITS[i])])
                else "normal")
ax.set_title("AUC of (price - water value of reservoir), per unit (800 random cases)")
fig.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout()
plt.show()
""")

md("""
**Units of the same plant.** The units of a plant start in a fixed order: the on/off pattern of Tokke's four units is
almost always "the first k units on". So "how many units of the plant run" (the weekly level) is a useful target for a
first-stage model (section 3).
""")

code("""
rows = []
for p, order in [("Tokke", ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"]), ("Vinje", ["Vinje_G1", "Vinje_G2", "Vinje_G3"])]:
    S = Y[:, [UNITS.index(u) for u in order]].transpose(0, 2, 1).reshape(-1, len(order))
    pat = pd.Series(["".join(map(str, r)) for r in S]).value_counts(normalize=True).head(5)
    rows += [{"plant": p, "unit order": " > ".join(u[-2:] for u in order), "on/off pattern": k, "share of hours": v}
             for k, v in pat.items()]
pd.DataFrame(rows).round(3)
""")

md("""
### 1.6 Cleaning

* Prices are hourly until 30 Sep 2025 and quarter-hourly after; we resample to hourly means.
* The 17 water value series form only **9 distinct groups** (identical columns), matching the hydraulic sub-systems;
  we keep one series per group.
* Storage of Hyljelihyl and Vatjern is a constant placeholder; excluded from storage features.
* `total_calculation_time` exists only for training cases (SHOP's runtime, a by-product of the label); dropped.
""")

code("""
dup = wv.T.drop_duplicates().index
print(f"{wv.shape[1]} water value columns -> {len(dup)} distinct series:")
for k in dup:
    print("   " + " = ".join(c for c in wv.columns if (wv[c] == wv[k]).all()))
print("constant storage columns:", [c for c in vol.columns if vol[c].nunique() == 1])
print("missing values in the training period:", int(uc.isna().sum().sum()), "in labels,",
      int(price["2015":"2022"].isna().sum()), "in prices,", int(wv.loc[:"2022"].isna().sum().sum()), "in water values")
""")

# ---------------------------------------------------------------- 2 FE
md("""
## 2. Feature engineering

One row per (case, unit, hour): 2,922 cases x 14 units x 168 hours = 6.9 M training rows. All features use only the
inputs of the case week. Features were built in groups from the EDA findings and **selected greedily by
cross-validation**: each round adds the group that raises validation AUC most, and a group is kept only if the gain is
above the seed noise and positive in at least two of the three validation years.

| group | # | what it contains | from EDA |
|---|---|---|---|
| `base` | 18 | unit, hour, day, price level / rank / z-score, intake water value, price - water value | 1.2 |
| `wv_all` | 27 | price - water value for all 9 water value groups | 1.5 |
| `econ` | 29 | runs of consecutive hours above the threshold: length, margin sum x capacity / start cost; rolling and daily margins | 1.1 (start costs) |
| `constraints` | 14 | minimum flows and volumes, headroom above the minimum volume | 1.1 |
| `mix`, `sys` (+ econ) | 34 | thresholds between two water values, e.g. 0.35 Totak + 0.65 Vinjevatn | 1.2, 1.5 |
| storage, inflow, price shape | 43 | storage of all reservoirs, inflows, intra-week price shape | 1.3, 1.4 |
| **`lpm`** | 16 | **effective margin from a linear program of the whole river system** (below) | 1.1, 1.2 |
""")

code("""
steps = pd.DataFrame([("base (18 features)", 0.9159), ("+ wv_all", 0.9720), ("+ econ", 0.9767), ("+ constraints", 0.9786),
                      ("+ mix / sys thresholds", 0.9811), ("+ storage, inflow,\\nprice shape", 0.9830),
                      ("+ lpm (LP effective\\nmargin)", 0.9874)], columns=["step", "dev AUC"])
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(steps["step"], steps["dev AUC"], "o-")
for x, y in zip(steps["step"], steps["dev AUC"]):
    ax.annotate(f"{y:.4f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax.set_ylim(0.91, 0.995)
ax.set_ylabel("validation AUC (2019-2021)")
ax.set_title("Greedy feature group selection (LightGBM)")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.show()
""")

md("""
**The LP effective margin.** The mixed thresholds approximate what really happens: SHOP optimises all reservoirs
together. We therefore wrote a small version of SHOP's problem (included in the short notebooks): for each case a
linear program over 168 hours with all reservoir balances, rivers, tunnels, unit capacities, start costs, minimum flows
and volumes, where each MWh is charged the end water value of its plant's intake. The solver also returns the
**shadow price** of water in every reservoir and hour (what one more cubic metre is worth there). From it,

  `effective margin = price - intake water value - (shadow price at intake - shadow price at outlet) per MWh`,

the threshold SHOP effectively faces when the network binds (Vinjevatn full or empty, spill, minimum flows). All cases
solve in about two minutes. As a single number it ranks hours better than the plain margin, most for the units that
depend on the rest of the system:
""")

code("""
z = np.load("cache/lpm_v1.npz")
pos = {k: i for i, k in enumerate(z["key"])}
LPM = z["m"][[pos[k] for k in start.asi8]]
res = pd.DataFrame({"price - intake water value": [roc_auc_score(Y[:, k].ravel(), margin(u).ravel()) for k, u in enumerate(UNITS)],
                    "LP effective margin": [roc_auc_score(Y[:, k].ravel(), LPM[:, k].ravel()) for k in range(14)]},
                   index=UNITS)
ax = res.plot.barh(figsize=(9.5, 5), color=["lightgray", "tab:green"], width=0.75)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("single-feature AUC over all training cases (no model)")
ax.set_title("Plain margin vs LP effective margin, per unit")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- 3 models
md("""
## 3. Models (predictor types)

All models were evaluated on the same folds (validation years 2019, 2020, 2021; 3 seeds). Best result per type:
""")

code("""
REG = pd.read_csv("experiments/registry.csv", dtype=str).fillna("")
for c in ["cv_2019", "cv_2020", "cv_2021", "cv_mean"]:
    REG[c] = pd.to_numeric(REG[c], errors="coerce")
fam = {"prior": "unit x hour prior (baseline)", "unit_logit": "logistic regression per unit",
       "seqnn": "neural network (1D CNN + BiGRU over 168 h)", "catboost": "CatBoost", "xgb": "XGBoost",
       "lgbm": "LightGBM", "lgbm_level": "two-stage LightGBM (weekly level -> hourly)"}
t = (REG[REG.model_family.isin(fam) & ~REG.status.str.contains("overfit")].dropna(subset=["cv_mean"])
     .sort_values("cv_mean").groupby("model_family").tail(1))
t.assign(model=t.model_family.map(fam)).set_index("model")[["cv_2019", "cv_2020", "cv_2021", "cv_mean"]] \\
    .rename(columns={"cv_2019": "2019", "cv_2020": "2020", "cv_2021": "2021", "cv_mean": "mean"}).sort_values("mean").round(4)
""")

md("""
* Gradient boosted trees on the engineered rows were clearly best; LightGBM and XGBoost are close.
* **Two-stage model.** Most of the remaining error is *how many hours* a unit runs in the week, not *which* hours
  (with the true weekly count and our hourly ranking the AUC would be 0.994). Stage 1 predicts each unit's weekly ON
  share; stage 2 is the hourly model with the stage-1 predictions of all 14 units as extra features.
* The neural network sees the whole week at once but was weaker, especially in the low-price year 2020.
""")

# ---------------------------------------------------------------- 4 hyperparameters
md("""
## 4. Hyperparameters

* An Optuna search (TPE sampler with pruning, objective = validation AUC) gained at most +0.0007 and did not pass our
  noise rule on the final features, so we kept simple values and changed them one at a time.
* Changes that passed: learning rate 0.1 -> 0.05 with 900 rounds; `min_data_in_leaf` 500 -> 2000 and `lambda_l2`
  1 -> 10 (stronger regularisation, better in every validation year).
* Final LightGBM: lr 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction 0.8, bagging 0.7,
  lambda_l2 10, 3 seeds. XGBoost uses the matching values (eta 0.05, 800 rounds, 127 leaves).
""")

# ---------------------------------------------------------------- 5 interpretation
md("""
## 5. Model interpretation

SHAP values (LightGBM's exact tree contributions) for the LightGBM model of the final submission, trained on the
years except 2021 and explained on 300,000 rows of 2021.
""")

code("""
I = Path("experiments/E0140_lgbm103_lpm/interpret")
shap = pd.read_csv(I / "shap_mean.csv", index_col=0).iloc[:, 0]
groups = pd.read_csv(I / "shap_groups.csv", index_col=0).iloc[:, 0]
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
top = shap.head(20)[::-1]
axes[0].barh(top.index, top.values, color=["tab:green" if i.startswith("lpm") else "tab:blue" for i in top.index])
axes[0].set_xlabel("mean |SHAP| (log-odds)")
axes[0].set_title("Top 20 features (green = LP effective margin group)")
g = groups.sort_values()
axes[1].barh(g.index, 100 * g.values, color=["tab:green" if i == "lpm" else "tab:gray" for i in g.index])
axes[1].set_xlabel("share of total |SHAP| (%)")
axes[1].set_title("Importance per feature group")
fig.tight_layout()
plt.show()
""")

md("""
The LP group carries about a third of all importance, more than the basic features. `unit_id` is first because the
base ON rate differs per unit. Per unit (most important features after `unit_id`):
""")

code("""
per_unit = pd.read_csv(I / "shap_unit.csv", index_col=0).drop(index="unit_id")
pd.DataFrame({u: per_unit[u].sort_values(ascending=False).index[:3] for u in per_unit.columns},
             index=["1st", "2nd", "3rd"]).T
""")

md("""
`lpm_pf` is the LP's planned output and `lpm_shadow` the part of the margin that comes from the rest of the network.
**Vinje and Haukeli rely most on `lpm_shadow`**: exactly the units whose behaviour the plain water value could not
explain in the EDA (1.2, 1.5).

**Partial dependence.** A PDP of one margin feature alone is almost flat, because about 15 features carry the same
information and the model can use any of them. We therefore use a what-if version: add a constant to every hourly
price, rebuild **all** features, and average the predicted ON probability per unit (150 cases of 2021).
""")

code("""
shift = pd.read_csv(I / "price_shift.csv")
pdp = pd.read_csv(I / "pdp.csv")
print("single-feature PDP of lpm_m, range of mean P(ON) per unit:",
      pdp[pdp.feature == "lpm_m"].groupby("unit").p_on.agg(lambda s: round(s.max() - s.min(), 3)).to_dict())
fig, ax = plt.subplots(figsize=(9, 4.6))
for k, (u, d) in enumerate(shift.groupby("unit", sort=False)):
    ax.plot(d["shift"], d.p_on, label=u, color=plt.cm.tab20(k / 14), ls="--" if u.endswith(("G2", "G3", "G4")) else "-")
ax.set_xlabel("constant added to every hourly price (EUR/MWh), all features rebuilt")
ax.set_ylabel("mean predicted P(ON)")
ax.set_title("What-if partial dependence on the price level")
ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout()
plt.show()
""")

md("""
From -35 EUR/MWh upwards every unit responds monotonically: higher prices, more hours ON, as the domain rule says
(at -40 a few curves turn up again; such low prices are outside what the model saw in training). The model has also learned
SHOP's start order without being told: at +40 EUR/MWh Tokke G1 > G3 > G4 > G2 and Vinje G1 > G2 > G3, the same order
as in the label patterns (1.5).
""")

# ---------------------------------------------------------------- 6 final
md("""
## 6. Final models and selection

* Each final model averages two structurally different members (plain hourly model + two-stage model), each over 3
  seeds, with equal weights in logit space. Fitted weights were never better on held-out years.
* We chose on validation and the 2022 holdout, never on the public leaderboard. Selection 2 uses another library as a
  hedge against model-specific errors on the private (2024) data.
* Leakage check: with labels shuffled within each year the models score 0.48-0.54 AUC (chance level).
* Both short notebooks start from the raw data, run offline and reproduce the submissions on 4 CPU cores / 32 GB RAM
  (103 and 87 minutes).
""")

code("""
pd.DataFrame({
    "Selection 1 (Short_notebook_1)": ["LightGBM + two-stage LightGBM", 0.99022, 0.98488, 0.99020, 0.98843, 0.98979, 0.99278],
    "Selection 2 (Short_notebook_2)": ["XGBoost + two-stage XGBoost", 0.98980, 0.98536, 0.98990, 0.98835, 0.98938, 0.99243]},
    index=["model", "validation 2019", "validation 2020", "validation 2021", "validation mean", "holdout 2022", "public LB"])
""")

# ---------------------------------------------------------------- 7 what did not work
md("""
## 7. What did not work

We recorded 176 experiments; each changed one thing and was judged by the same rule. Each dot is one experiment, the
line is the best model so far. Most ideas did not help:
""")

code("""
REG["n"] = REG.exp_id.str[1:].astype(int)
d = REG.dropna(subset=["cv_mean"])
best = d[d.status.str.contains("candidate|kept|member of|superseded") & (d.model_family != "seqnn")].set_index("n").cv_mean.cummax()
fig, ax = plt.subplots(figsize=(9, 3.6))
over = d.status.str.contains("overfit")
ax.scatter(d.n[~over], d.cv_mean[~over], s=10, c="tab:gray", label="experiment")
ax.scatter(d.n[over], d.cv_mean[over], s=14, c="tab:red", label="overfit (2022 holdout dropped)")
ax.step(best.index, best.values, where="post", color="tab:green", label="best model so far")
ax.set_ylim(0.95, 0.99)
ax.set_xlabel("experiment number")
ax.set_ylabel("validation AUC")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
""")

md("""
| idea | result |
|---|---|
| stacking a second model on out-of-fold predictions | validation up, 2022 holdout down: overfit |
| exact on/off schedule from a mixed-integer version of the system model | validation up, holdout down: overfit |
| blends with XGBoost / CatBoost / neural network / per-plant models | small gains in 2020 only, below noise |
| realised storage inside the week ("future volume") | strong alone, adds nothing on top of the other features |
| hyperparameter tuning beyond regularisation | within noise |
| more physics on top of the LP (other water values, head losses, commitment DP) | within noise |

The full list with all numbers is in `experiments/registry.csv` and `experiments/FINAL_REPORT.md`.
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "Report.ipynb"
    nbf.write(nb, out)
    print("wrote", out)
    if not a.no_exec:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=1800", "--ExecutePreprocessor.kernel_name=ucml", str(out)],
                       cwd=ROOT, check=True, env={**os.environ, "JUPYTER_PATH": str(ROOT / ".venv/share/jupyter")})
        nb = nbf.read(out, as_version=4)       # executed with the repo venv kernel; keep a generic kernelspec
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, out)
        print("executed", out)


if __name__ == "__main__":
    main()
