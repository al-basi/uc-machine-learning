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

TDT4173 Modern Machine Learning in Practice, course project report

Kaggle team name: [52] The Kirks

| Name | Student ID |
|---|---|
| Alper Yarenbasi | 132483 |
| Larry Cheng | 139284 |
| Magnus Weedon-fekjaer | 159534 |

The task is to predict, for every one-week case, which of the 14 generating units in the Tokke-Vinje river system the
scheduling tool SHOP switches on in each of the 168 hours. We predict a probability per unit and hour, and the score is
the ROC AUC over all of them.

Our final models reach an AUC of 0.988 on the validation years 2019-2021, 0.990 on 2022 (which we kept aside until the
end) and 0.993 on the public leaderboard. `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb` reproduce the two
selected submissions.

Contents
1. Exploratory data analysis: 1.1 domain knowledge, 1.2 is the data intuitive, 1.3 how the data was generated,
   1.4 individual features, 1.5 pairs and groups of features, 1.6 clean up features
2. Feature engineering: all features, features vs target, correlation, feature selection, the LP effective margin
3. Models (predictor types)
4. Hyperparameters
5. Model interpretation: SHAP and partial dependence
6. Final models and selection
7. What did not work
""")

md("""
### Setup

Libraries, a few constants and the raw data. The helper `heatmap` draws the coloured tables used below.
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

The subsections follow the six EDA items in the course's grading guide.

### 1.1 Search domain knowledge

The labels are planned on/off decisions from SHOP, the short-term hydropower scheduling tool made by SINTEF. They are
for the Tokke-Vinje river system in Telemark, which has 17 reservoirs, 9 power plants and 14 units.

SHOP maximises the income from selling power minus the value of the water it uses. Water left in a reservoir at the end
of the week is worth its water value (EUR/MWh). A unit should therefore run when the price is above the water value of
the water it uses. Start costs and what happens further down the river change this a bit.

SHOP first decides which units are on (unit commitment) and then how much they produce. The commitment is either solved
with binary variables or with relaxed variables and a rule: a unit counts as ON if it uses at least half of its minimum
discharge. The course introduction describes our task as predicting these binary decisions. SINTEF has also published
work on predicting them with neural networks (Barjaktarevic, Kong, Yang and Naversen, 2026).

Sources: the SHOP documentation (docs.shop.sintef.energy), the course introduction slides and the dataset description.

The river system as seen from each plant, from the topology file:
""")

code("""
pd.DataFrame({"units": [sum(plant_of(u) == p for u in UNITS) for p in INTAKE],
              "intake reservoir": list(INTAKE.values()),
              "outlet": [OUTLET[p] for p in INTAKE]}, index=list(INTAKE))
""")

md("""
### 1.2 Check if the data is intuitive

If the rule above holds, the share of hours ON should jump from 0 to 1 where the price passes the water value of the
unit's intake reservoir. For most units it does. For Vinje and Haukeli, and partly Tokke, the curve is much flatter, so
their decision depends on more than their own reservoir. Both Vinje and Haukeli run into Vinjevatn, a small lake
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

Each case is one SHOP run over 168 hours, and a new case starts every day. Two cases in a row therefore share 144 of
their 168 hours. A random train/validation split would leak, so we validate on whole years with a 7-day gap
(validation years 2019, 2020 and 2021, and 2022 kept as a final holdout).

The inputs of a case are the hourly prices and inflows, the storage at the start, the water values at the start and end
of the week, and minimum flow and volume constraints.

The storage file is the real history, not SHOP's plan, and reality does not follow the plan. The change in a plant's
intake storage over the week is therefore only partly related to how much the plant was planned to run:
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

Overall the target is balanced (52 % ON), but it differs a lot between units and years. Prices were very low in 2020
and very high in 2022, and the water values follow them. The model has to work in all of these price levels.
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

Price and water values move together. Their daily Spearman correlation is 0.6-0.8, so neither of them alone says
whether a unit runs. The difference between them does, which is why most of our features are margins (price minus a
threshold).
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
Which water value does each unit follow? The table shows the AUC of price minus the end water value of each reservoir
group, for each unit. Bold is the unit's own intake (Vinje's intake Vaamarvatn has the same water value as Totak). Most
units follow their own intake. Vinje follows Vinjevatn, the lake below it, better than its own intake, and Tokke and
Haukeli are somewhere between two reservoirs. This is where the mixed thresholds in section 2 come from.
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
Units in the same plant start in a fixed order. For Tokke's four units the on/off pattern is nearly always "the first
k units are on". So the number of units a plant runs in a week is a useful thing to predict on its own, which we use in
the two-stage model (section 3).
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

- Prices are hourly until 30 Sep 2025 and every 15 minutes after that. We take hourly means (setup cell).
- The 17 water value series are only 9 different series. We keep one per group.
- The storage of Hyljelihyl and Vatjern never changes, so we leave them out of the storage features.
- `total_calculation_time` (SHOP's run time) exists only for the training cases and comes from the same run as the
  label, so we drop it.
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

We use one row per (case, unit, hour), which gives 2,922 x 14 x 168 = 6.9 million training rows. All features are
computed from the inputs of the case's own week. We built them in groups, each based on something from the EDA:

| group | features | content | from |
|---|---|---|---|
| `base` | 18 | unit, hour, day, price level, rank and z-score, intake water value, price minus water value | 1.2 |
| `wv_all` | 27 | price minus the water value of each of the 9 water value groups | 1.5 |
| `econ` | 29 | runs of hours above the threshold (length, margin sum compared to the start cost), rolling and daily margins | 1.1 |
| `constraints` | 14 | minimum flows and volumes, storage above the minimum volume | 1.1 |
| `mix`, `sys` and their econ versions | 34 | thresholds between two water values, e.g. 0.35 Totak + 0.65 Vinjevatn | 1.2, 1.5 |
| storage, inflow, price shape | 43 | start storage of all reservoirs, weekly inflows, shape of the price curve | 1.3, 1.4 |
| `lpm` | 16 | margin from a linear program of the whole river system (2.5) | 1.1, 1.2 |

### 2.1 All features

The final LightGBM model uses 193 features, listed below by group. Reading the names: `pmwv_X` is price minus the end
water value of reservoir X; `wve` and `wvs` are the end and start water value; `in_` and `out_` mean the margin over the
intake or outlet water value; `run_len`, `run_msum` and `run_value` describe the current run of hours above the
threshold (`run_value` is the margin sum times capacity divided by the start cost); `roll k` is a rolling mean over k
hours; `mix`, `sys` and `syshv` are mixed thresholds; `vol0` is start storage; `infwk` weekly inflow; `minf` and `minv`
minimum flow and volume; `lpm` the LP margin. The code for all of them is in the short notebooks.
""")

code("""
# Saved results for the LightGBM model of the final submission (feature list, a row sample, SHAP and PDP values).
# They were computed once with the same feature code as in the short notebooks, since that takes about 20 minutes.
INTERPRET = Path("experiments/E0140_lgbm103_lpm/interpret")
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

The AUC of each feature on its own, on a random sample of 200,000 training rows. An AUC below 0.5 is flipped, so 0.5
means useless and 1 means perfect. The best single features are margins, with the LP margins at the top. Raw levels
such as price, water value or storage are weak on their own.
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

Spearman correlation between some key features, on the same sample.

The price itself hardly correlates with the margin `p_minus_wve` (-0.08) but does with the water value (0.67). Across
weeks the price level mostly moves the threshold, not the decision. The margins over different thresholds are strongly
correlated with each other: 0.8-0.98 for the intake and LP margins and their run and rolling versions, and 0.5-0.7 for
the mixed and system thresholds. They carry the same signal with slightly different thresholds.

Tree models cope well with correlated features, since they just split on whichever works best. We therefore did not
remove correlated features one by one, but kept or dropped whole groups by cross-validation (2.4). The correlation is
also the reason the partial dependence plot of a single margin in section 5 is almost flat.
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

We selected groups greedily. In each round we added the group that raised the validation AUC most. A group was kept
only if the gain was larger than the noise between seeds and positive in at least two of the three validation years.
The validation AUC after each kept step (LightGBM, same parameters):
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

The mixed thresholds are only an approximation, since SHOP optimises all reservoirs together. So we wrote a small
version of SHOP's problem as a linear program (LP) for each case. It has all reservoir balances, rivers, tunnels, unit
capacities, start costs and the minimum flows and volumes, and every MWh is charged the end water value of its plant's
intake. The code is in the short notebooks.

The solver also gives the shadow price of water in each reservoir and hour, which is what one more cubic metre is worth
there. We use it to define

  `effective margin = price - intake water value - (shadow price at intake - shadow price at outlet) per MWh`

This is the threshold a unit really faces when the system is constrained, for example when Vinjevatn is full or empty.
All 3,647 cases solve in about two minutes on 16 cores. On its own it ranks the hours better than the plain margin, especially for the
units that depend on the rest of the system:
""")

code("""
lp = np.load("cache/lpm_v1.npz")                       # saved LP results of all cases (same LP code as the short notebooks)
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

We tried the model types below, all on the same validation years and with 3 seeds. The table shows the best result of
each type:
""")

code("""
registry = pd.read_csv("experiments/registry.csv", dtype=str).fillna("")      # one row per experiment
for col in ["cv_2019", "cv_2020", "cv_2021", "cv_mean"]:
    registry[col] = pd.to_numeric(registry[col], errors="coerce")

MODEL_TYPES = {"prior": "unit x hour prior (baseline)", "unit_logit": "logistic regression per unit",
               "seqnn": "neural network (1D CNN + BiGRU over 168 h)", "catboost": "CatBoost", "xgb": "XGBoost",
               "lgbm": "LightGBM", "lgbm_level": "two-stage model (weekly level, then hourly)"}

valid = registry[registry.model_family.isin(MODEL_TYPES) & ~registry.status.str.contains("overfit")]
valid = valid.dropna(subset=["cv_mean"])
best = valid.loc[valid.groupby("model_family").cv_mean.idxmax()]
best = best.assign(model=best.model_family.map(MODEL_TYPES)).set_index("model").sort_values("cv_mean")
best = best[["cv_2019", "cv_2020", "cv_2021", "cv_mean"]]
best.columns = ["2019", "2020", "2021", "mean"]
best.round(4)
""")

md("""
Gradient boosted trees on the feature rows were clearly best, with LightGBM and XGBoost close to each other.

Most of the error that was left came from how many hours a unit runs in a week, not from which hours. If we gave the
model the true weekly number of ON hours, the AUC with our hourly ranking would be 0.994. This led to the two-stage
model. Stage 1 predicts each unit's share of ON hours in the week, and stage 2 is the hourly model with the stage-1
predictions of all 14 units as extra features. To avoid leakage, stage 1 is trained on 5 time blocks so that every
training case gets a prediction from a model that did not see it.

The neural network (1D convolutions and a GRU over the 168 hours) sees the whole week at once, but it was weaker,
especially in the low-price year 2020.
""")

# ================================================================ 4 hyperparameters
md("""
## 4. Hyperparameters

We first ran an Optuna search (TPE sampler with pruning) for LightGBM with the validation AUC as objective. The best
trials were at most 0.0007 better than our hand-set values, about the size of the seed noise, and did not pass our rule
for keeping a change. After that we changed one parameter at a time and used the same rule as for features (2.4).

LightGBM changes that passed: learning rate 0.1 to 0.05 with 900 rounds, and stronger regularisation with
`min_data_in_leaf` 500 to 2000 and `lambda_l2` 1 to 10 (better in all three validation years). Tried and dropped:
learning rate 0.025, 63 or 255 leaves, `feature_fraction` 0.5, bagging 0.5, `max_bin` 1023, extra trees and giving
recent years a higher weight.

XGBoost got the same tree size as LightGBM (lossguide with 127 leaves) and the same row and column sampling. Only the
learning rate was tested on its own (0.1 to 0.05 with 800 rounds instead of 400, +0.0007).

Stage 1 of the two-stage model is a small LightGBM. Its settings were chosen once by hand and not tuned.

The values used in the short notebooks:

| model | hyperparameters |
|---|---|
| LightGBM | learning rate 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction 0.8, bagging 0.7, lambda_l2 10, max_bin 255 |
| XGBoost | eta 0.05, 800 rounds, lossguide with 127 leaves, min_child_weight 50, subsample 0.7, colsample_bytree 0.8, lambda 1, max_bin 256 |
| stage 1 of the two-stage model (LightGBM) | learning rate 0.03, 600 rounds, 31 leaves, min_data_in_leaf 50, feature_fraction 0.7, bagging 0.8, lambda_l2 1, 5 time blocks |
| all | 3 seeds per model, two models averaged in logit space with equal weights |
""")

# ================================================================ 5 interpretation
md("""
## 5. Model interpretation

### 5.1 SHAP

SHAP values for the LightGBM model in our final submission, using LightGBM's built-in tree SHAP. The model was trained
on all years except 2021 and explained on 300,000 rows from 2021.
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
The LP features carry about a third of the total importance, more than the base features. `unit_id` is at the top
because the ON rate differs a lot between units. The three most important features for each unit (without `unit_id`):
""")

code("""
shap_per_unit = pd.read_csv(INTERPRET / "shap_unit.csv", index_col=0).drop(index="unit_id")
pd.DataFrame({unit: shap_per_unit[unit].nlargest(3).index for unit in shap_per_unit.columns},
             index=["1st", "2nd", "3rd"]).T
""")

md("""
`lpm_pf` is the power the LP plans for the unit, and `lpm_shadow` is the part of the margin that comes from the rest
of the network. Vinje and Haukeli rely most on `lpm_shadow`. These are the same units whose behaviour the plain water
value could not explain in the EDA (1.2 and 1.5).

### 5.2 Partial dependence

A partial dependence plot of one margin feature is almost flat, because around 15 features carry the same information
(2.3) and the model can use any of them. We therefore made a "what-if" version instead: add a constant to every hourly
price, rebuild all the features, and average the predicted ON probability for each unit (150 cases from 2021).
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
From -35 EUR/MWh and up, every unit runs more when the price goes up, as expected. At -40 a few curves go up again,
but prices that low are outside what the model saw in training. The order of the curves also matches how SHOP starts
the units: at +40 EUR/MWh Tokke G1 > G3 > G4 > G2 and Vinje G1 > G2 > G3, the same order as in the labels (1.5).
""")

# ================================================================ 6 final
md("""
## 6. Final models and selection

Each final model is the average of two different models, the plain hourly model and the two-stage model, each trained
with 3 seeds. They are averaged in logit space with equal weights, since fitted weights were never better on years the
weights had not seen.

We chose the two submissions using the validation years and the 2022 holdout, not the public leaderboard. The second
one uses XGBoost instead of LightGBM, in case one of the libraries does worse on the test data (2023-2024).

As a leakage check, we shuffled the labels within each year and retrained. The models then scored 0.48-0.54, which is
chance level. Both short notebooks start from the raw data and run offline on 4 CPU cores and 32 GB RAM.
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

We logged 176 experiments. Each changed one thing and was judged by the same rule. Each dot below is one experiment and
the line is the best model so far. Most ideas did not help:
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
| stacking a second model on out-of-fold predictions | better on validation, worse on 2022 (overfit) |
| on/off schedule from a mixed-integer version of the LP | better on validation, worse on 2022 (overfit) |
| adding XGBoost, CatBoost, neural network or per-plant models to the blend | small gains in 2020 only, below the noise |
| storage during the week ("future volume") | strong on its own, adds nothing on top of the other features |
| more hyperparameter tuning | within the noise |
| more physics on top of the LP (other water values, head losses, a commitment DP) | within the noise |

All experiments with their scores are listed in `experiments/registry.csv` in our repository.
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
