"""Write Report.ipynb (the long notebook / report) at the repo root and execute it so the outputs are saved.

    python tools/build_report.py [--no-exec]

Sections follow the grading guide (the six EDA items, feature engineering, predictor types, model interpretation).
The report reads the raw data in data/, experiments/registry.csv, the LP margin cache cache/lpm_v1.npz (written by
src/shop_milp.py via tools/milp_cache.py) and experiments/E0140_lgbm103_lpm/interpret/ (tools/interpret.py E0140 and
tools/feature_sample.py E0140). Graders do not run it; the saved outputs are the report.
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


# ================================================================ title and setup
md("""
# Predicting SHOP unit commitment in the Tokke-Vinje system

**TDT4173 Modern Machine Learning, course project report.**
Team: `[<group nr>] <team name>`, `<full names>`, `<student IDs>` *(TODO: fill in)*

**Task.** For every one-week case (168 hours) predict, for each of the 14 generating units, the probability that the
hydropower scheduling tool SHOP switches the unit on. Metric: ROC AUC over all case x unit x hour cells.

**Result.** Validation years 2019-2021: AUC 0.988. Untouched year 2022: 0.990. Public leaderboard: 0.993.
The two selected submissions are reproduced by `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb`.

**Contents**
1. Exploratory data analysis (1.1 domain knowledge, 1.2 is the data intuitive, 1.3 how the data was generated,
   1.4 individual features, 1.5 pairs and groups of features, 1.6 clean up features)
2. Feature engineering (all features, features vs target, correlation, selection, the LP effective margin)
3. Models (predictor types)
4. Hyperparameters
5. Model interpretation (SHAP, partial dependence)
6. Final models and selection
7. What did not work
""")

md("""
### Setup: libraries, constants and data
""")

code("""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
""")

code("""
# The 14 units in the order of the label columns, and the hydraulic layout of the 9 plants
UNITS = ["Hogga_G1", "Tokke_G1", "Tokke_G2", "Tokke_G3", "Tokke_G4", "Lio_G1", "Byrte_G1",
         "Vinje_G1", "Vinje_G2", "Vinje_G3", "Haukeli_G1", "Songa_G1", "Kjela_G1", "Vesle Kjela_G1"]
INTAKE = {"Hogga": "Bandak", "Tokke": "Vinjevatn", "Lio": "Byrtevatn", "Byrte": "Botnedalsvatn",
          "Vinje": "Vaamarvatn", "Haukeli": "Vatjern", "Songa": "Songavatn", "Kjela": "Foersvatn",
          "Vesle Kjela": "Kjelavatn"}
OUTLET = {"Hogga": "sea", "Tokke": "Bandak", "Lio": "river -> Bandak", "Byrte": "Byrtevatn",
          "Vinje": "Vinjevatn", "Haukeli": "Vinjevatn", "Songa": "Totak", "Kjela": "Hyljelihyl",
          "Vesle Kjela": "Foersvatn"}
HOURS = 168          # one case = one week


def plant_of(unit):
    return unit.rsplit("_", 1)[0]            # "Tokke_G3" -> "Tokke"
""")

code("""
DATA = Path("data")

# Labels: one row per case, 14 x 168 columns -> array (cases, units, hours)
labels = pd.read_csv(DATA / "kernel/Unit_commitment_decisions.csv")
labels["starttime"] = pd.to_datetime(labels["starttime"], utc=True)
label_cols = [c for c in labels.columns if c.startswith("result_committed_")]
Y = labels[label_cols].to_numpy(np.int8).reshape(len(labels), len(UNITS), HOURS)
start = pd.DatetimeIndex(labels["starttime"])
year = start.year.to_numpy()

# Inputs
price = pd.read_csv(DATA / "kernel/Historical_day_ahead_price_2015_2025.csv", index_col=0, parse_dates=True).iloc[:, 0]
price = price.resample("h").mean()                      # quarter-hourly after Sep 2025 -> hourly
water_value = pd.read_csv(DATA / "kernel/Synthetic_water_value_2015_2024.csv", index_col=0, parse_dates=True)
storage = pd.read_csv(DATA / "kernel/Historical_volume_2015_2024.csv", index_col=0, parse_dates=True)

print(f"{len(labels)} training cases from {start.min():%Y-%m-%d} to {start.max():%Y-%m-%d}")
print(f"{Y.size / 1e6:.1f} million labelled cells, share ON = {Y.mean():.3f}")
""")

code("""
# Per case: the hourly price of its week (cases x 168) and the water values at the end of its week
case_hours = start.repeat(HOURS) + pd.to_timedelta(np.tile(np.arange(HOURS), len(start)), unit="h")
P = price.reindex(case_hours).to_numpy().reshape(len(start), HOURS)
wv_end = water_value.reindex(start.normalize() + pd.Timedelta(days=7)).reset_index(drop=True)


def intake_margin(unit):
    \"\"\"Price minus the end water value of the unit's intake reservoir, shape (cases, 168).\"\"\"
    return P - wv_end[INTAKE[plant_of(unit)]].to_numpy()[:, None]


def heatmap(ax, table, title, cmap="viridis", vmin=0, vmax=1, fmt="{:.2f}", bold=None):
    \"\"\"Coloured table with the value written in each cell; bold(i, j) -> True marks a cell.\"\"\"
    im = ax.imshow(table.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.values[i, j]
            r, g, b, _ = im.cmap(im.norm(value))
            dark_cell = 0.3 * r + 0.6 * g + 0.1 * b < 0.5
            ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=6.5,
                    color="white" if dark_cell else "black",
                    fontweight="bold" if bold and bold(i, j) else "normal")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.035)
""")

# ================================================================ 1 EDA
md("""
## 1. Exploratory data analysis

The six subsections follow the six EDA items of the course's grading guide.

### 1.1 Search domain knowledge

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
pd.DataFrame({"units": [sum(plant_of(u) == p for u in UNITS) for p in INTAKE],
              "intake reservoir": list(INTAKE.values()),
              "outlet": [OUTLET[p] for p in INTAKE]}, index=list(INTAKE))
""")

md("""
### 1.2 Check if the data is intuitive

If the domain rule holds, the share of hours ON should jump from 0 to 1 where the price crosses the water value of
the unit's intake reservoir. It does for most units. For **Vinje** and **Haukeli** (and partly Tokke) the curve is
much flatter: their decision depends on more than their own reservoir. Both discharge into Vinjevatn, a small lake
(9 Mm3) right above Tokke.
""")

code("""
bins = np.linspace(-40, 40, 33)
bin_centres = (bins[1:] + bins[:-1]) / 2

fig, ax = plt.subplots(figsize=(8, 4.4))
for unit in ["Byrte_G1", "Songa_G1", "Tokke_G1", "Hogga_G1", "Vinje_G1", "Haukeli_G1"]:
    m = intake_margin(unit).ravel()
    on = Y[:, UNITS.index(unit)].ravel()
    which_bin = np.digitize(m, bins)
    share_on = [on[which_bin == b].mean() if (which_bin == b).sum() > 200 else np.nan for b in range(1, len(bins))]
    ax.plot(bin_centres, share_on, label=f"{unit} (AUC {roc_auc_score(on, m):.3f})")
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("price - end water value of the intake reservoir (EUR/MWh)")
ax.set_ylabel("share of hours ON")
ax.set_title("Units run when the price is above their water value")
ax.legend(fontsize=7.5)
plt.tight_layout()
plt.show()
""")

md("""
### 1.3 Understand how the data was generated

* Each case is one SHOP run of 168 hours; a new case starts every day, so **consecutive cases share 144 of 168 hours**.
  A random train/validation split would leak, so we validate on whole years with a 7-day gap (purged year folds:
  validation 2019, 2020, 2021; 2022 kept as a final holdout).
* Inputs per case: hourly prices, hourly inflows, storage at the start, water values at the start and end of the week,
  minimum flow and volume constraints.
* The storage file is the **realised** history, not SHOP's plan (reality differs from the plan), so the change of a
  plant's intake storage during the week only partly reflects how much the plant was planned to run:
""")

code("""
rows = []
for p in ["Tokke", "Vinje", "Hogga", "Kjela"]:
    reservoir = INTAKE[p]
    at_start = storage[reservoir].reindex(start.normalize()).to_numpy()
    at_end = storage[reservoir].reindex(start.normalize() + pd.Timedelta(days=7)).to_numpy()
    share_on = Y[:, [i for i, u in enumerate(UNITS) if plant_of(u) == p]].mean(axis=(1, 2))
    ok = ~np.isnan(at_start + at_end)
    rows.append({"plant": p, "intake": reservoir,
                 "corr(storage change, share ON)": np.corrcoef(at_end[ok] - at_start[ok], share_on[ok])[0, 1]})
pd.DataFrame(rows).set_index("plant").round(2)
""")

md("""
### 1.4 Explore individual features

The target is balanced overall (52 % ON) but differs a lot by unit and by year. Prices changed regime over the period:
very low in 2020, very high in 2022, and the water values follow them. Any model must work across these regimes.
""")

code("""
share_on = pd.DataFrame({y: Y[year == y].mean(axis=(0, 2)) for y in np.unique(year)}, index=UNITS)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
heatmap(axes[0], share_on, "Share of hours ON, per unit and year")
axes[1].plot(price["2015":"2022"].resample("MS").mean(), lw=1.6, color="k", label="price")
for reservoir in ["Vinjevatn", "Bandak"]:
    axes[1].plot(water_value.loc["2015":"2022", reservoir].resample("MS").mean(), lw=1.0,
                 label=f"water value {reservoir}")
axes[1].set_ylabel("EUR/MWh (monthly mean)")
axes[1].set_title("Price and water values over time")
axes[1].legend(fontsize=7.5)
fig.tight_layout()
plt.show()
""")

md("""
### 1.5 Explore pairs and groups of features

**Price and water values move together.** The water values follow the price level (daily Spearman correlation
0.6-0.8), so neither the price nor a water value alone decides whether a unit runs; their *difference* does. This is
why almost all our features are margins (price minus a threshold).
""")

code("""
WV_GROUPS = ["Kjelavatn", "Foersvatn", "Totak", "Botnedalsvatn", "Songavatn", "Vatjern", "Vinjevatn", "Bandak",
             "Byrtevatn"]                       # one column per group of identical water value series (see 1.6)
daily = water_value.loc["2015":"2022", WV_GROUPS].join(price["2015":"2022"].resample("D").mean().rename("price"))

fig, ax = plt.subplots(figsize=(7.5, 5.5))
heatmap(ax, daily.corr(method="spearman"), "Spearman correlation, daily price and water values", cmap="Blues")
plt.tight_layout()
plt.show()
""")

md("""
**Which water value does each unit follow?** Single-feature AUC of price minus the end water value of each reservoir
group (bold = the unit's own intake; Vinje's intake Vaamarvatn has the Totak water value). Most units follow their own
intake, but Vinje follows the lake *below* it (Vinjevatn) better than its own intake, and Tokke and Haukeli sit between
two reservoirs. This led to the "mixed threshold" features in section 2.
""")

code("""
cases = np.random.default_rng(0).choice(len(labels), 800, replace=False)      # a sample keeps this fast
auc_table = pd.DataFrame(index=UNITS, columns=WV_GROUPS, dtype=float)
for k, unit in enumerate(UNITS):
    for reservoir in WV_GROUPS:
        m = P[cases] - wv_end[reservoir].to_numpy()[cases, None]
        auc_table.loc[unit, reservoir] = roc_auc_score(Y[cases, k].ravel(), m.ravel())

own_group = {u: {"Vaamarvatn": "Totak"}.get(INTAKE[plant_of(u)], INTAKE[plant_of(u)]) for u in UNITS}
fig, ax = plt.subplots(figsize=(9, 5.5))
heatmap(ax, auc_table, "AUC of (price - water value of reservoir), per unit", cmap="RdYlGn", vmin=0.5,
        bold=lambda i, j: WV_GROUPS[j] == own_group[UNITS[i]])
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
for p, order in [("Tokke", ["Tokke_G1", "Tokke_G3", "Tokke_G4", "Tokke_G2"]),
                 ("Vinje", ["Vinje_G1", "Vinje_G2", "Vinje_G3"])]:
    states = Y[:, [UNITS.index(u) for u in order]]                  # (cases, units of the plant, hours)
    states = states.transpose(0, 2, 1).reshape(-1, len(order))     # one row per hour: e.g. [1, 1, 0, 0]
    patterns = pd.Series(["".join(map(str, s)) for s in states]).value_counts(normalize=True).head(5)
    for pattern, share in patterns.items():
        rows.append({"plant": p, "unit order": " > ".join(u[-2:] for u in order),
                     "on/off pattern": pattern, "share of hours": round(share, 3)})
pd.DataFrame(rows)
""")

md("""
### 1.6 Clean up features

* Prices are hourly until 30 Sep 2025 and quarter-hourly after; we resample to hourly means (setup cell).
* The 17 water value series form only **9 distinct groups** (identical columns), matching the hydraulic sub-systems;
  we keep one series per group.
* Storage of Hyljelihyl and Vatjern is a constant placeholder; excluded from storage features.
* `total_calculation_time` exists only for training cases (SHOP's runtime, a by-product of the label); dropped.
""")

code("""
# Water value columns that are identical to each other
distinct = water_value.T.drop_duplicates().index
print(f"{water_value.shape[1]} water value columns -> {len(distinct)} distinct series:")
for col in distinct:
    same = [c for c in water_value.columns if (water_value[c] == water_value[col]).all()]
    print("   " + " = ".join(same))

print("\\nstorage columns that never change:", [c for c in storage.columns if storage[c].nunique() == 1])
print("missing values 2015-2022:", int(labels.isna().sum().sum()), "in labels,",
      int(price["2015":"2022"].isna().sum()), "in prices,",
      int(water_value.loc[:"2022"].isna().sum().sum()), "in water values")
""")

# ================================================================ 2 feature engineering
md("""
## 2. Feature engineering

One row per (case, unit, hour): 2,922 cases x 14 units x 168 hours = 6.9 million training rows. All features use only
the inputs of the case week. Features were built in groups from the EDA findings:

| group | # | what it contains | from EDA |
|---|---|---|---|
| `base` | 18 | unit, hour, day, price level / rank / z-score, intake water value, price - water value | 1.2 |
| `wv_all` | 27 | price - water value for all 9 water value groups | 1.5 |
| `econ` | 29 | runs of consecutive hours above the threshold: length, margin sum x capacity / start cost; rolling and daily margins | 1.1 (start costs) |
| `constraints` | 14 | minimum flows and volumes, headroom above the minimum volume | 1.1 |
| `mix`, `sys` (+ econ) | 34 | thresholds between two water values, e.g. 0.35 Totak + 0.65 Vinjevatn | 1.2, 1.5 |
| storage, inflow, price shape | 43 | storage of all reservoirs, inflows, intra-week price shape | 1.3, 1.4 |
| **`lpm`** | 16 | **effective margin from a linear program of the whole river system** (2.5) | 1.1, 1.2 |

### 2.1 All features

The final LightGBM model uses 193 features. How to read the names: `pmwv_X` = price minus the end water value of
reservoir X; `wve` / `wvs` = end / start water value; `in_` / `out_` = margin over the intake / outlet water value;
`*_run_len`, `*_run_msum`, `*_run_value` = length and margin sum of the current run of hours above the threshold
(value = margin sum x capacity / start cost); `*_roll k` = rolling mean over k hours; `mix`, `sys`, `syshv` = mixed
thresholds; `vol0` = storage at the start; `infwk` = weekly inflow; `minf` / `minv` = minimum flow / volume;
`lpm` = LP effective margin. The feature code itself is in the short notebooks.
""")

code("""
INTERPRET = Path("experiments/E0140_lgbm103_lpm/interpret")          # outputs of the final LightGBM model
group_of = pd.read_csv(INTERPRET / "feature_groups.csv", index_col=0)["group"]
GROUP_ORDER = ["base", "wv_all", "econ", "constraints", "mix", "mix_econ", "sys", "sys_econ", "sys_econ_hv",
               "vol_all", "inflow_all", "price_shape", "lpm"]

feature_table = pd.DataFrame({
    "features": group_of.groupby(group_of).size(),
    "names": group_of.groupby(group_of).apply(lambda names: ", ".join(names.index)),
}).reindex(GROUP_ORDER)
print("total number of features:", len(group_of))
with pd.option_context("display.max_colwidth", None):
    display(feature_table.style.set_properties(**{"text-align": "left", "font-size": "8pt"}))
""")

md("""
### 2.2 Features versus the target

Single-feature AUC of every feature on a random sample of 200,000 training rows (an AUC below 0.5 is flipped, so
0.5 = useless and 1 = perfect). The best single features are margins, with the LP margin group on top; raw levels
(price, water value, storage) are weak on their own.
""")

code("""
sample = pd.read_parquet(INTERPRET / "feature_sample.parquet")   # 200,000 random training rows of the 193 features
features = list(group_of.index)

single_auc = {}
for f in features:
    if sample[f].nunique() > 1:
        auc = roc_auc_score(sample["y"], sample[f].fillna(sample[f].median()))
        single_auc[f] = max(auc, 1 - auc)
single_auc = pd.Series(single_auc).sort_values(ascending=False)
group_colour = dict(zip(GROUP_ORDER, plt.cm.tab20(np.linspace(0, 1, len(GROUP_ORDER)))))

fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.4, 1]})
top = single_auc.head(25)[::-1]
axes[0].barh(top.index, top.values, color=[group_colour[group_of[f]] for f in top.index])
axes[0].set_title("25 strongest single features (colour = group)")
best_per_group = single_auc.groupby(group_of.reindex(single_auc.index)).max().reindex(GROUP_ORDER)[::-1]
axes[1].barh(best_per_group.index, best_per_group.values, color=[group_colour[g] for g in best_per_group.index])
axes[1].set_title("Strongest feature per group")
for ax in axes:
    ax.set_xlim(0.5, 1)
    ax.set_xlabel("single-feature AUC")
fig.tight_layout()
plt.show()
""")

md("""
### 2.3 Correlation between features

Spearman correlation between key features on the 200,000 sampled rows. Two things stand out:

* The price itself is almost uncorrelated with the margin `p_minus_wve` (-0.08) and correlated with the water value
  (0.67): across weeks the price level mostly moves the threshold, not the decision. This is why we model margins.
* The margins are strongly correlated with each other: intake and LP margins and their run / rolling versions
  0.8-0.98, the mixed and system thresholds 0.5-0.7. They describe the same economic signal with different thresholds.

Tree models handle this well (they pick the best split among correlated features), so we did not remove correlated
features one by one; whole groups were kept or dropped by cross-validation (2.4). The redundancy also explains why a partial dependence
plot of a single margin is almost flat (section 5).
""")

code("""
KEY_FEATURES = ["price", "wve_in", "p_minus_wve", "p_div_wve", "p_z_wk", "p_rank_day", "in_roll13", "in_run_value",
                "p_minus_wve_out", "mix60_m", "sys_tv65_m", "sys_run_value", "lpm_m", "lpm_shadow", "lpm_pf",
                "lpm_run_value", "vol_in_frac", "inflow_in_wk", "minv_headroom_Totak"]
fig, ax = plt.subplots(figsize=(11, 8.5))
heatmap(ax, sample[KEY_FEATURES].corr(method="spearman"), "Spearman correlation between key features",
        cmap="RdBu_r", vmin=-1, vmax=1)
plt.tight_layout()
plt.show()
""")

md("""
### 2.4 Feature selection

Groups were **selected greedily by cross-validation**: each round adds the group that raises the validation AUC most,
and a group is kept only if the gain is larger than the seed noise and positive in at least two of the three
validation years. Validation AUC after each accepted step (LightGBM, same parameters):
""")

code("""
steps = pd.Series({"base (18 features)": 0.9159, "+ wv_all": 0.9720, "+ econ": 0.9767, "+ constraints": 0.9786,
                   "+ mix / sys thresholds": 0.9811, "+ storage, inflow,\\nprice shape": 0.9830,
                   "+ lpm (LP effective\\nmargin)": 0.9874})
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(steps.index, steps.values, "o-")
for x, y in steps.items():
    ax.annotate(f"{y:.4f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax.set_ylim(0.91, 0.995)
ax.set_ylabel("validation AUC (2019-2021)")
ax.set_title("Greedy feature group selection")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.show()
""")

md("""
### 2.5 The LP effective margin

The mixed thresholds approximate what really happens: SHOP optimises all reservoirs together. We therefore wrote a
small version of SHOP's problem (included in the short notebooks): for each case a linear program over 168 hours with
all reservoir balances, rivers, tunnels, unit capacities, start costs, minimum flows and volumes, where each MWh is
charged the end water value of its plant's intake. The solver also returns the **shadow price** of water in every
reservoir and hour (what one more cubic metre is worth there). From it,

  `effective margin = price - intake water value - (shadow price at intake - shadow price at outlet) per MWh`,

the threshold SHOP effectively faces when the network binds (Vinjevatn full or empty, spill, minimum flows). All cases
solve in about two minutes. As a single number it ranks hours better than the plain margin, most for the units that
depend on the rest of the system:
""")

code("""
lp = np.load("cache/lpm_v1.npz")                       # LP margins of all cases, computed by the LP code
row_of_case = {key: i for i, key in enumerate(lp["key"])}
lp_margin = lp["m"][[row_of_case[k] for k in start.asi8]]      # (cases, units, hours), training cases only

comparison = pd.DataFrame({
    "price - intake water value": [roc_auc_score(Y[:, k].ravel(), intake_margin(u).ravel()) for k, u in enumerate(UNITS)],
    "LP effective margin": [roc_auc_score(Y[:, k].ravel(), lp_margin[:, k].ravel()) for k in range(len(UNITS))],
}, index=UNITS)
ax = comparison.plot.barh(figsize=(9.5, 5), color=["lightgray", "tab:green"], width=0.75)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("single-feature AUC over all training cases (no model)")
ax.set_title("Plain margin vs LP effective margin, per unit")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")

# ================================================================ 3 models
md("""
## 3. Models (predictor types)

All models were evaluated on the same folds (validation years 2019, 2020, 2021; 3 seeds). Best result per type:
""")

code("""
registry = pd.read_csv("experiments/registry.csv", dtype=str).fillna("")      # one row per experiment
for col in ["cv_2019", "cv_2020", "cv_2021", "cv_mean"]:
    registry[col] = pd.to_numeric(registry[col], errors="coerce")

MODEL_TYPES = {"prior": "unit x hour prior (baseline)", "unit_logit": "logistic regression per unit",
               "seqnn": "neural network (1D CNN + BiGRU over 168 h)", "catboost": "CatBoost", "xgb": "XGBoost",
               "lgbm": "LightGBM", "lgbm_level": "two-stage LightGBM (weekly level -> hourly)"}

valid = registry[registry.model_family.isin(MODEL_TYPES) & ~registry.status.str.contains("overfit")]
valid = valid.dropna(subset=["cv_mean"])
best = valid.loc[valid.groupby("model_family").cv_mean.idxmax()]
best = best.assign(model=best.model_family.map(MODEL_TYPES)).set_index("model").sort_values("cv_mean")
best = best[["cv_2019", "cv_2020", "cv_2021", "cv_mean"]]
best.columns = ["2019", "2020", "2021", "mean"]
best.round(4)
""")

md("""
* Gradient boosted trees on the engineered rows were clearly best; LightGBM and XGBoost are close.
* **Two-stage model.** Most of the remaining error is *how many hours* a unit runs in the week, not *which* hours
  (with the true weekly count and our hourly ranking the AUC would be 0.994). Stage 1 predicts each unit's weekly ON
  share; stage 2 is the hourly model with the stage-1 predictions of all 14 units as extra features.
* The neural network sees the whole week at once but was weaker, especially in the low-price year 2020.
""")

# ================================================================ 4 hyperparameters
md("""
## 4. Hyperparameters

* An Optuna search (TPE sampler with pruning, objective = validation AUC) gained at most +0.0007 and did not pass our
  noise rule on the final features, so we kept simple values and changed them one at a time.
* Changes that passed: learning rate 0.1 -> 0.05 with 900 rounds; `min_data_in_leaf` 500 -> 2000 and `lambda_l2`
  1 -> 10 (stronger regularisation, better in every validation year).
* Final LightGBM: lr 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction 0.8, bagging 0.7,
  lambda_l2 10, 3 seeds. XGBoost uses the matching values (eta 0.05, 800 rounds, 127 leaves).
""")

# ================================================================ 5 interpretation
md("""
## 5. Model interpretation

### 5.1 SHAP

SHAP values (LightGBM's exact tree contributions) for the LightGBM model of the final submission, trained on the
years except 2021 and explained on 300,000 rows of 2021.
""")

code("""
mean_abs_shap = pd.read_csv(INTERPRET / "shap_mean.csv", index_col=0).iloc[:, 0]
group_share = pd.read_csv(INTERPRET / "shap_groups.csv", index_col=0).iloc[:, 0].sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
top = mean_abs_shap.head(20)[::-1]
axes[0].barh(top.index, top.values, color=["tab:green" if f.startswith("lpm") else "tab:blue" for f in top.index])
axes[0].set_xlabel("mean |SHAP| (log-odds)")
axes[0].set_title("Top 20 features (green = LP effective margin group)")
axes[1].barh(group_share.index, 100 * group_share.values,
             color=["tab:green" if g == "lpm" else "tab:gray" for g in group_share.index])
axes[1].set_xlabel("share of total |SHAP| (%)")
axes[1].set_title("Importance per feature group")
fig.tight_layout()
plt.show()
""")

md("""
The LP group carries about a third of all importance, more than the basic features. `unit_id` is first because the
base ON rate differs per unit. The three most important features per unit (after `unit_id`):
""")

code("""
shap_per_unit = pd.read_csv(INTERPRET / "shap_unit.csv", index_col=0).drop(index="unit_id")
pd.DataFrame({unit: shap_per_unit[unit].nlargest(3).index for unit in shap_per_unit.columns},
             index=["1st", "2nd", "3rd"]).T
""")

md("""
`lpm_pf` is the LP's planned output and `lpm_shadow` the part of the margin that comes from the rest of the network.
**Vinje and Haukeli rely most on `lpm_shadow`**: exactly the units whose behaviour the plain water value could not
explain in the EDA (1.2, 1.5).

### 5.2 Partial dependence

A PDP of one margin feature alone is almost flat, because about 15 features carry the same information (2.3) and the
model can use any of them. We therefore use a what-if version: add a constant to every hourly price, rebuild **all**
features, and average the predicted ON probability per unit (150 cases of 2021).
""")

code("""
single_pdp = pd.read_csv(INTERPRET / "pdp.csv")
pdp_range = single_pdp[single_pdp.feature == "lpm_m"].groupby("unit").p_on.agg(lambda p: p.max() - p.min())
print("single-feature PDP of lpm_m, change in mean P(ON):", pdp_range.round(3).to_dict())

price_shift = pd.read_csv(INTERPRET / "price_shift.csv")
fig, ax = plt.subplots(figsize=(9, 4.6))
for k, (unit, d) in enumerate(price_shift.groupby("unit", sort=False)):
    ax.plot(d["shift"], d.p_on, label=unit, color=plt.cm.tab20(k / 14),
            ls="--" if unit.endswith(("G2", "G3", "G4")) else "-")
ax.set_xlabel("constant added to every hourly price (EUR/MWh), all features rebuilt")
ax.set_ylabel("mean predicted P(ON)")
ax.set_title("What-if partial dependence on the price level")
ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.tight_layout()
plt.show()
""")

md("""
From -35 EUR/MWh upwards every unit responds monotonically: higher prices, more hours ON, as the domain rule says
(at -40 a few curves turn up again; such low prices are outside what the model saw in training). The model has also
learned SHOP's start order without being told: at +40 EUR/MWh Tokke G1 > G3 > G4 > G2 and Vinje G1 > G2 > G3, the same
order as in the label patterns (1.5).
""")

# ================================================================ 6 final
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
    "Selection 2 (Short_notebook_2)": ["XGBoost + two-stage XGBoost", 0.98980, 0.98536, 0.98990, 0.98835, 0.98938, 0.99243],
}, index=["model", "validation 2019", "validation 2020", "validation 2021", "validation mean", "holdout 2022", "public LB"])
""")

# ================================================================ 7 what did not work
md("""
## 7. What did not work

We recorded 176 experiments; each changed one thing and was judged by the same rule. Each dot is one experiment, the
line is the best model so far. Most ideas did not help:
""")

code("""
registry["number"] = registry.exp_id.str[1:].astype(int)
scored = registry.dropna(subset=["cv_mean"])
overfit = scored.status.str.contains("overfit")
kept = scored.status.str.contains("candidate|kept|member of|superseded") & (scored.model_family != "seqnn")
best_so_far = scored[kept].set_index("number").cv_mean.cummax()

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.scatter(scored.number[~overfit], scored.cv_mean[~overfit], s=10, c="tab:gray", label="experiment")
ax.scatter(scored.number[overfit], scored.cv_mean[overfit], s=14, c="tab:red", label="overfit (2022 holdout dropped)")
ax.step(best_so_far.index, best_so_far.values, where="post", color="tab:green", label="best model so far")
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
