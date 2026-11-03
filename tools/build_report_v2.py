"""Write Report_v2.ipynb (the long notebook / report) at the repo root and execute it so the outputs are saved.

    python tools/build_report_v2.py [--no-exec]

Sections follow the grading guide (the six EDA items, feature engineering, predictor types, model interpretation).
The report reads the raw data in data/, experiments/registry.csv, the LP and MILP caches cache/{lpm,lpv,lpt,milp,milpv,
milpl,milpq}_v1.npz (written by src/features.py with src/shop_milp.py), cache/tau_inverse.npz
(tools/analysis/threshold_inverse.py), experiments/E0222_lgbm_lpt_milpq/interpret/ (tools/interpret.py E0222 and
tools/feature_sample.py E0222), and the metrics and out-of-fold predictions of E0224 and E0226. Graders do not run it;
the saved outputs are the report.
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

Our best model reaches an AUC of 0.9937 on the validation years 2019-2021, 0.9932 on 2022 (which we kept aside until the
end) and 0.9960 on the public leaderboard. `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb` reproduce the two
selected submissions.

The largest step came late and from the physics, not from the model: three corrections to our own model of the river
system (section 2.5) raised the validation AUC from 0.9884 to 0.9937, without fitting any new numbers.

Contents
1. Exploratory data analysis: 1.1 domain knowledge, 1.2 is the data intuitive, 1.3 how the data was generated,
   1.4 individual features, 1.5 pairs and groups of features, 1.6 clean up features
2. Feature engineering: all features, features vs target, correlation, feature selection, LP and MILP models of the
   river system
3. Models (predictor types)
4. Hyperparameters
5. Model interpretation: SHAP and partial dependence
6. Final models and selection: the two selections, the checks, where the model still errs
7. What did not work
""")

md("""
### Setup

Libraries, a few constants and the raw data. The helper `heatmap` draws the coloured tables used below.
""")

code("""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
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
| `mix`, `sys` and their econ versions | 47 | thresholds between two water values, e.g. 0.35 Totak + 0.65 Vinjevatn | 1.2, 1.5 |
| storage, inflow, price shape | 42 | start storage of all reservoirs, weekly inflows, shape of the price curve | 1.3, 1.4 |
| `lpt` | 16 | margin from a linear program (LP) of the whole river system (2.5) | 1.1, 1.2 |
| `milpq` | 5 | on/off schedule from a mixed-integer version of the same model (2.5) | 1.1, 1.5 |

### 2.1 All features

The final LightGBM model uses 198 features, listed below by group. Reading the names: `pmwv_X` is price minus the end
water value of reservoir X; `wve` and `wvs` are the end and start water value; `in_` and `out_` mean the margin over the
intake or outlet water value; `run_len`, `run_msum` and `run_value` describe the current run of hours above the
threshold (`run_value` is the margin sum times capacity divided by the start cost); `roll k` is a rolling mean over k
hours; `mix`, `sys` and `syshv` are mixed thresholds; `vol0` is start storage; `infwk` weekly inflow; `minf` and `minv`
minimum flow and volume; `lpt_` the LP results; `milpq_` the MILP schedule. The code for all of them is in the short
notebooks.
""")

code("""
# Saved results for the LightGBM model of the final submission (feature list, a row sample, SHAP and PDP values).
# They were computed once with the same feature code as in the short notebooks, since that takes hours on 4 cores.
INTERPRET = Path("experiments/E0222_lgbm_lpt_milpq/interpret")
group_of = pd.read_csv(INTERPRET / "feature_groups.csv", index_col=0)["group"]
GROUP_ORDER = ["base", "wv_all", "econ", "constraints", "mix", "mix_econ", "sys", "sys_econ", "sys_econ_hv",
               "vol_all", "inflow_all", "price_shape", "lpt", "milpq"]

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
means useless and 1 means perfect. The best single features are the weekly share of the MILP schedule and the LP margins.
Raw levels such as price, water value or storage are weak on their own.
""")

code("""
sample = pd.read_parquet(INTERPRET / "feature_sample.parquet")   # 200,000 random training rows of the 198 features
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
correlated with each other: 0.77-0.98 for the intake and LP margins and their run and rolling versions, and 0.5-0.7 for
the mixed and system thresholds. They carry the same signal with slightly different thresholds. The MILP schedule
`milpq_u` also follows them (0.83 with the LP margin, 0.65 with the plain margin), but it is a binary decision that
includes the start costs.

Tree models cope well with correlated features, since they just split on whichever works best. We therefore did not
remove correlated features one by one, but kept or dropped whole groups by cross-validation (2.4). The correlation is
also the reason the partial dependence plot of a single margin in section 5 is almost flat.
""")

code("""
KEY_FEATURES = ["price", "wve_in", "p_minus_wve", "p_div_wve", "p_z_wk", "p_rank_day", "in_roll13", "in_run_value",
                "p_minus_wve_out", "mix60_m", "sys_tv65_m", "sys_run_value", "lpt_m", "lpt_shadow", "lpt_pf",
                "lpt_run_value", "milpq_u", "milpq_u_wk", "vol_in_frac", "inflow_in_wk", "minv_headroom_Totak"]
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
                   "+ mix / sys\\nthresholds": 0.9811, "+ storage, inflow,\\nprice shape": 0.9830,
                   "+ first LP\\n(lpm)": 0.9874, "LP with priced\\ndumps (lpv)": 0.9906,
                   "+ MILP\\n(milpv)": 0.9910, "+ head losses\\n(lpl, milpl)": 0.9927,
                   "+ tunnel, PQ\\n(lpt, milpq)": 0.9933})
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(steps.index, steps.values, "o-")
for x, y in steps.items():
    ax.annotate(f"{y:.4f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
ax.set_ylim(0.91, 1.0)
ax.set_ylabel("validation AUC (2019-2021)")
ax.set_title("Greedy feature group selection")
plt.xticks(fontsize=8)
plt.tight_layout()
plt.show()
""")

md("""
The last four steps replace the LP group or add the MILP group instead of adding new ideas. They are the corrections
described next.

### 2.5 LP and MILP models of the river system

The mixed thresholds are only an approximation, since SHOP optimises all reservoirs together. So we wrote a small
version of SHOP's problem for each case. It has all reservoir balances, rivers, tunnels, unit capacities, start costs and
the minimum flows and volumes, and every MWh is charged the end water value of its plant's intake. It uses the inputs of
the case and the topology file, and no number in it is fitted to the labels. The one thing taken from the labels is the
start order of the Tokke and Vinje units (1.5). We solve it in two forms with HiGHS. The code is in the short notebooks.

**LP (linear program).** The on/off variables are relaxed. The solver gives the shadow price of water in each reservoir
and hour, which is what one more cubic metre is worth there. We use it to define

  `effective margin = price - intake water value - (shadow price at intake - shadow price at outlet) per MWh`

This is the threshold a unit really faces when the system is constrained, for example when Vinjevatn is full or empty.
All 3,647 cases solve in about five minutes on 16 cores.

**MILP (mixed-integer program).** The on/off variables are binary, so start costs and minimum loads count in full. This
gives an on/off schedule, and it needs up to 60 seconds per case. Its schedule is the `milpq` feature group.

Our first version scored 0.9874 with the LP margin, and the first MILP overfitted (section 7). When we then compared the
schedules with the labels, level errors of 0.28 showed that the models themselves were wrong, so we looked for what SHOP
includes and we had left out. That gave three corrections.

**Correction 1: water that skips a plant has to pay for it (`dump="value"`).** Without this, a plant could pass its water
around the plant below at the small bypass cost in the topology (10). The water reached the lower reservoir and kept its
value without producing there, so plants along a river behaved as if they were not connected. Now a river leaving a
reservoir costs the water value it skips, which is the same loss as producing at the plant below without the income. This
fits what we saw in 1.5, where Vinje followed the lake below it better than its own intake.

**Correction 2: head losses (`loss=True`).** Water loses head in the main tunnel (`main_loss` x Q^2) and the penstocks.
The loss grows with the total flow, so each extra unit in a plant produces less from the same water. Units start in a fixed
order (1.5), and each gets the power it adds to the plant at its best-efficiency discharge. A later unit therefore needs a
higher price for the same water value. These factors come straight from the topology file.

**Correction 3: the feeding tunnel and the PQ curves (`loss="tunnel"`, `pq=True`).** The tunnel from Totak to Vaamarvatn
counts as head loss for Vinje, in both the LP and the MILP. The MILP alone also gets the convex PQ curve of each unit: the
water it needs at minimum load, then two slopes up to the best point and to full load, with the water value charged on the
actual discharge.

The effect per unit of the LP margin on its own, with no trained model, up to 2021 (2022 is not used):
""")

code("""
TRAIN_YEARS = year <= 2021


def cached(tag, field):
    \"\"\"Saved LP or MILP result for the training cases, in the order of the labels (cases, units, hours).\"\"\"
    z = np.load(f"cache/{tag}_v1.npz")          # same code as the short notebooks
    row_of_case = {key: i for i, key in enumerate(z["key"])}
    return np.nan_to_num(z[field][[row_of_case[k] for k in start.asi8]].astype(float), nan=0.0)


def schedule_score(u, margin):
    \"\"\"Rank by the schedule first; the LP margin only orders the hours inside on and off.\"\"\"
    return u * 1000 + np.clip(margin, -500, 500)


lp_first, lp_dump, lp_final = cached("lpm", "m"), cached("lpv", "m"), cached("lpt", "m")
milp_final = cached("milpq", "u")
k = TRAIN_YEARS
comparison = pd.DataFrame({
    "price - intake water value": [roc_auc_score(Y[k, u].ravel(), intake_margin(g)[k].ravel()) for u, g in enumerate(UNITS)],
    "first LP (lpm)": [roc_auc_score(Y[k, u].ravel(), lp_first[k, u].ravel()) for u in range(14)],
    "correction 1 (lpv)": [roc_auc_score(Y[k, u].ravel(), lp_dump[k, u].ravel()) for u in range(14)],
    "corrections 1-3, without PQ curves (lpt)": [roc_auc_score(Y[k, u].ravel(), lp_final[k, u].ravel()) for u in range(14)],
    "MILP schedule + LP (milpq, lpt)": [roc_auc_score(Y[k, u].ravel(), schedule_score(milp_final[k, u], lp_final[k, u]).ravel())
                                        for u in range(14)],
}, index=UNITS)
ax = comparison.plot.barh(figsize=(10, 7), color=["lightgray", "tab:olive", "tab:cyan", "tab:green", "tab:purple"], width=0.82)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("AUC 2015-2021 of one number per unit and hour (no trained model)")
ax.set_title("From the plain margin to the corrected physics, per unit")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
""")

md("""
The Vinje units gain most from correction 1 (from about 0.80 to 0.92-0.97), which fits the explanation above. Lio does not
move with the LP versions, and only the MILP, where its start cost counts in full, lifts it. The same comparison in numbers
for the whole system. Because nothing is fitted, the earlier and later years can be compared directly. The corrections
help in both, so they are not tuned to one period.
""")

code("""
rows = []
for name, tag, lp_tag in [("first model", "milp", "lpm"), ("+ correction 1", "milpv", "lpv"),
                          ("+ correction 2", "milpl", "lpl"), ("+ correction 3", "milpq", "lpt")]:
    u_all, margin_all = cached(tag, "u"), cached(lp_tag, "m")
    for period, k in [("2015-2018", year <= 2018), ("2019-2021", (year >= 2019) & TRAIN_YEARS)]:
        y, u, margin = Y[k], u_all[k], margin_all[k]
        rows.append({"model": name, "period": period,
                     "LP margin AUC": roc_auc_score(y.ravel(), margin.ravel()),
                     "MILP accuracy": (u == y).mean(),
                     "MILP weekly level error": np.sqrt(((u.mean(2) - y.mean(2)) ** 2).mean(0)).mean(),
                     "MILP + LP AUC": roc_auc_score(y.ravel(), schedule_score(u, margin).ravel())})
pd.DataFrame(rows).set_index(["model", "period"]).round(3).unstack("period", sort=False)
""")

md("""
The weekly level error is the root mean square error of each unit's share of ON hours in a case, averaged over the units.
Correction 3 lowers it further, even though the AUC of the MILP + LP number hardly moves. That was the reason for trying it,
since the weekly level is the largest error we have (section 6). It also helped the full model: from 0.9927 to 0.9933.

Correction 2 can be checked against the labels. For each unit and case up to 2018 we measured the price threshold that
best separates its ON and OFF hours (tau) and compared it with the intake water value. In this table both are relative to
the first unit of the plant:
""")

code("""
sys.path.insert(0, ".")
from src.shop_milp import System, START_ORDER

system = System(yaml.safe_load(open(DATA / "extended/Tokke_Vinje_topology.yaml")))
typical_storage = storage.loc[:"2018"].median().to_dict()
with_loss, _ = system.conversions(typical_storage, loss=True)

tau_file = np.load("cache/tau_inverse.npz")     # (cases, units): threshold, fit error, censored week
rows = []
for plant in ["Tokke", "Vinje"]:
    first = START_ORDER[plant][0]
    measured = {}
    for g in START_ORDER[plant]:
        u = UNITS.index(g)
        wv = wv_end[INTAKE[plant]].to_numpy()
        ok = (year <= 2018) & (tau_file["cens"][:, u] == 0) & (tau_file["err"][:, u] < 0.06) & (wv > 3)
        measured[g] = np.median(tau_file["tau"][ok, u] / wv[ok])
    for g in START_ORDER[plant]:
        rows.append({"plant": plant, "unit (in start order)": g,
                     "water needed per MWh, from the topology": with_loss[first] / with_loss[g],
                     "tau / water value, from the labels": measured[g] / measured[first]})
pd.DataFrame(rows).set_index(["plant", "unit (in start order)"]).round(3)
""")

md("""
The order is the same in both columns, but the spread in the labels is wider. Head losses therefore explain the direction
and only part of the size, and the model has to learn the rest. The labels were used for this check only, not to set any
number in the LP or MILP.
""")

# ================================================================ 3 models
md("""
## 3. Models (predictor types)

We tried the model types below, all on the same validation years. The table shows the best result of each type, and which
features that result used. Only LightGBM ran on the final features, so the table does not compare the types on equal terms:
""")

code("""
registry = pd.read_csv("experiments/registry.csv", dtype=str).fillna("")      # one row per experiment
for col in ["cv_2019", "cv_2020", "cv_2021", "cv_mean", "holdout_2022"]:
    registry[col] = pd.to_numeric(registry[col], errors="coerce")

MODEL_TYPES = {"prior": "unit x hour prior (baseline)", "unit_logit": "logistic regression per unit",
               "seqnn": "neural network over all units (1D CNN + BiGRU over 168 h)",
               "unitnn": "neural network per unit (dilated 1D CNN + BiGRU over 168 h, shared between units)",
               "catboost": "CatBoost", "xgb": "XGBoost",
               "lgbm": "LightGBM", "lgbm_level": "two-stage LightGBM (weekly level, then hourly)"}
FEATURES_USED = {"prior": "none", "unit_logit": "5 features", "seqnn": "first LP (lpm)", "unitnn": "corrections 1-2 (lpl, milpl)",
                 "catboost": "first LP (lpm)", "xgb": "first LP (lpm)", "lgbm": "final (lpt, milpq)",
                 "lgbm_level": "final (lpt, milpq)"}

valid = registry[registry.model_family.isin(MODEL_TYPES) & ~registry.status.str.contains("overfit")]
valid = valid.dropna(subset=["cv_mean"])
best = valid.loc[valid.groupby("model_family").cv_mean.idxmax()]
best = best.assign(model=best.model_family.map(MODEL_TYPES), features=best.model_family.map(FEATURES_USED))
best = best.set_index("model").sort_values("cv_mean")
best = best[["features", "cv_2019", "cv_2020", "cv_2021", "cv_mean", "holdout_2022"]]
best.columns = ["features", "2019", "2020", "2021", "mean", "holdout 2022"]
best.round(4).fillna("-")
""")

md("""
Gradient boosted trees on the feature rows were clearly best. On the same features with the first LP, LightGBM (0.9874),
XGBoost (0.9875) and CatBoost (0.9862) were close to each other. We did not rerun XGBoost or CatBoost on the corrected
physics, so LightGBM's rise from 0.9874 to 0.9933 comes from the features and says nothing about LightGBM against them.

Most of the error comes from how many hours a unit runs in a week, not from which hours. This led to the two-stage
model. Stage 1 predicts each unit's share of ON hours in the week, and stage 2 is the hourly model with the stage-1
predictions of all 14 units as extra features. To avoid leakage, stage 1 is trained on 5 time blocks so that every
training case gets a prediction from a model that did not see it. It is still true for the final model: section 6 shows
that the validation AUC would be 0.9985 instead of 0.9937 if we knew each unit's true weekly level.

We tried two neural networks. One takes all units at once and one runs per unit with shared weights, and both see the whole
week. They were weaker than the trees alone, especially in the low-price year 2020 for the first one. Their errors differed
from those of the trees, though: adding the per-unit network with a fixed weight of 0.1 to our tree blend at that time
gave +0.0005 on validation and on 2022 and raised the public score from 0.9928 to 0.9932. That blend needs a GPU, and the
physics corrections then gave ten times that gain.

We then reran the per-unit network with the same settings on the features with corrections 1-2 (`lpl`, `milpl`). It rose from
0.9815 to 0.9888, so the physics helps another model type at least as much as it helped the trees. It also adds less to the
trees now: at the same weight of 0.1 the gain over selection 2, which uses the same features, is +0.00018 (positive in all
three years, but below our limit of 0.0002). We did not try other weights, since that would tune on the validation years,
and the final models contain no neural network.

We also tried stacking a second model on out-of-fold predictions, separate models per plant, and post-processing with an
HMM over the hours (section 7).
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

We did not tune the tree parameters again after the physics corrections, so the values below were chosen on the older
features. A new search may gain a little, but the earlier one suggests it would be about the size of the noise.

For the per-unit neural network we ran a sweep of six settings: width 128-256, BiGRU size 128-256 with 1-3 layers, dropout
0.1-0.3, learning rate 0.0003-0.001, 40-80 epochs, batch size 4-16 and weight decay 0.0001-0.001. They scored 0.9796-0.9817
on validation and 0.9789-0.9822 on 2022. We used the setting that gained most in the blend (width 256, BiGRU 256 x 2, dropout
0.2, learning rate 0.0005, 60 epochs, batch size 8), not the best one alone.

The LP and MILP have a few settings of their own. These were set by hand, not tuned on the labels, and the rest of their
numbers come from the input files. The time limit is the only one that limits the result (section 6).

The values used in the short notebooks:

| model | hyperparameters |
|---|---|
| LightGBM | learning rate 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction 0.8, bagging 0.7, lambda_l2 10, max_bin 255 |
| stage 1 of the two-stage model (LightGBM) | learning rate 0.03, 600 rounds, 31 leaves, min_data_in_leaf 50, feature_fraction 0.7, bagging 0.8, lambda_l2 1, 5 time blocks |
| MILP (HiGHS) | time limit 60 s per case, relative gap 0.001 |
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
axes[0].barh(top.index, top.values, color=["tab:green" if f.startswith("lpt") else "tab:purple" if f.startswith("milpq")
                                           else "tab:blue" for f in top.index])
axes[0].set_xlabel("mean |SHAP| (log-odds)")
axes[0].set_title("Top 20 features (green = LP group, purple = MILP group)")
axes[1].barh(group_share.index, 100 * group_share.values,
             color=["tab:green" if g == "lpt" else "tab:purple" if g == "milpq" else "tab:gray" for g in group_share.index])
axes[1].set_xlabel("share of total |SHAP| (%)")
axes[1].set_title("Importance per feature group")
fig.tight_layout()
plt.show()
""")

md("""
The 21 LP and MILP features carry 58 % of the total importance (LP 37 %, MILP 21 %), against 14 % for the 18 base features.
SHAP splits the credit between correlated features, so this says what the model uses, not what it would lose without them
(that is the gain in 2.4). `unit_id` is near the top because the ON rate differs a lot between units. The three most
important features for each unit (without `unit_id`):
""")

code("""
shap_per_unit = pd.read_csv(INTERPRET / "shap_unit.csv", index_col=0).drop(index="unit_id")
pd.DataFrame({unit: shap_per_unit[unit].nlargest(3).index for unit in shap_per_unit.columns},
             index=["1st", "2nd", "3rd"]).T
""")

md("""
`lpt_pf` is the power the LP plans for the unit, `lpt_m` the effective margin, `milpq_u` the MILP's on/off decision for the
hour and `milpq_u_wk` the share of hours the MILP has the unit on that week. Every unit has its top three from these
features. Which one comes first differs and makes sense for the plants. The later Tokke units (G3, G4, G2) rely first on the
margin, which contains the head-loss factor that separates them. Haukeli, Kjela and Vinje G3 rely first on the MILP. Haukeli
and Vinje G3 are the units the plain water value explained worst in the EDA (1.2), and they still have the largest level
errors (section 6).

### 5.2 Partial dependence

A partial dependence plot of one margin feature is almost flat, because many features carry the same information (2.3) and
the model can use any of them. We therefore made a "what-if" version instead: add a constant to every hourly price, rebuild
all the features with the LP and MILP solved again at the new prices, and average the predicted ON probability for each
unit (150 cases from 2021).
""")

code("""
single_pdp = pd.read_csv(INTERPRET / "pdp.csv")
pdp_range = single_pdp[single_pdp.feature == "lpt_m"].groupby("unit").p_on.agg(lambda p: p.max() - p.min())
print("single-feature PDP of lpt_m, change in mean P(ON):", pdp_range.round(3).to_dict())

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
Over the whole range from -40 to +40 EUR/MWh every unit runs more when the price goes up, as expected. With the first LP a
few curves turned up again below -35, and with the corrected physics they no longer do. The order of the curves also
matches how SHOP starts the units: Tokke G1 > G3 > G4 > G2 and Vinje G1 > G2 > G3, the same order as in the labels (1.5).
Songa stands out by flattening at about 0.6 above +15 EUR/MWh. We did not look into why.
""")

# ================================================================ 6 final
md("""
## 6. Final models and selection

Each final model is the average of two different models, the plain hourly model and the two-stage model, each trained
with 3 seeds. They are averaged in logit space with equal weights, since fitted weights were never better on years the
weights had not seen.

We chose the two submissions using the validation years and the 2022 holdout, not the public leaderboard. Selection 1 has
all three corrections and is best on both. Selection 2 stops at correction 2. It scores a little lower, but its MILP is
simpler, reached the time limit in far fewer cases (the last row below) and takes less time. Both use LightGBM, so they
are less different from each other than a pair of different libraries would be. We did not run XGBoost on the final
features.

Both short notebooks start from the raw data. We ran each with the network blocked on 4 CPU cores and 32 GB RAM:
""")

code("""
def selection(folder, name, public, milp_tag):
    metrics = json.load(open(f"experiments/{folder}/metrics.json"))
    verify = json.load(open(f"experiments/{folder}/verify.json"))
    years = [metrics["folds"][y]["plain_avg"] for y in ("2019", "2020", "2021")]
    return {"members": name,
            "validation 2019": round(years[0], 4), "validation 2020": round(years[1], 4), "validation 2021": round(years[2], 4),
            "validation mean": round(np.mean(years), 4), "holdout 2022": round(metrics["holdout_2022"], 4),
            "public LB, reference run": public[0], "public LB, notebook output": public[1],
            "notebook run time (4 cores, 32 GB)": f"{verify['wall_min'] / 60:.1f} hours",
            "peak memory": f"{verify['peak_ram_gb']:.1f} GB",
            "MILP cases at the time limit": f"{int((np.load(f'cache/{milp_tag}_v1.npz')['status'] == 1).sum())} of 3647"}


pd.DataFrame({
    "Selection 1 (Short_notebook_1)": selection("E0226_blend_222_223", "LightGBM + two-stage LightGBM on lpt, milpq",
                                                (0.99602, 0.99599), "milpq"),
    "Selection 2 (Short_notebook_2)": selection("E0224_blend_219_220", "LightGBM + two-stage LightGBM on lpl, milpl",
                                                (0.99565, 0.99563), "milpl"),
})
""")

md("""
**Reproducing the score.** The MILP has a time limit in seconds, so the hardest cases can get a different schedule on a
different machine. The notebook output and the reference run were made on differently loaded machines. They have a Spearman
correlation of 0.9994 (selection 1) and 0.9995 (selection 2), and 0.1 % of the cells differ by more than 0.1. The public
score differs by 0.00003 and 0.00002. We think the time limit is the cause, but did not test it separately.

**Leakage checks.** Nothing here uses labels of the validation years, the storage during the week or
`total_calculation_time`. We also retrained every member with the labels shuffled within each year (one seed, one
permutation of the cells), where an honest pipeline should score about 0.5:

| member | 2019 | 2020 | 2021 | mean |
|---|---|---|---|---|
| plain, selection 1 | 0.581 | 0.496 | 0.487 | 0.521 |
| two-stage, selection 1 | 0.459 | 0.452 | 0.516 | 0.476 |
| plain, selection 2 | 0.571 | 0.448 | 0.516 | 0.512 |
| two-stage, selection 2 | 0.410 | 0.490 | 0.547 | 0.483 |

The means are close to 0.5. Single years move further, in both directions: 0.57-0.58 for the plain model on 2019 and
0.41-0.46 for the two-stage model on the same year. We ran one permutation for the trees, so we cannot say how much of this
is chance for this permutation. The neural network, which we ran with six permutations, had a mean of about 0.47.

**Overfitting.** Both the validation mean and the 2022 holdout rose together across all three corrections, and the corrections
contain no fitted numbers. We checked the public score only after a model had been judged on validation and the holdout.

### 6.1 Where the model still errs

Out-of-fold predictions of selection 1, from models that did not see the year in question:
""")

code("""
def member_logit(folder):
    oof = pd.read_parquet(f"experiments/{folder}/artifacts/oof.parquet")
    p = np.clip(oof[label_cols].to_numpy().reshape(len(oof), 14, HOURS), 1e-6, 1 - 1e-6)
    return oof["Run No"], np.log(p / (1 - p))


runs, plain_logit = member_logit("E0222_lgbm_lpt_milpq")
runs_level, level_logit = member_logit("E0223_level_lpt_milpq")
assert (runs == runs_level).all()
logit_oof = (plain_logit + level_logit) / 2                 # the equal-weight average, as in the submission
p_oof = 1 / (1 + np.exp(-logit_oof))
case_of_run = pd.Series(np.arange(len(labels)), index=labels["Run No"].to_numpy())
rows_oof = case_of_run.loc[runs].to_numpy()
y_oof, year_oof = Y[rows_oof], year[rows_oof]
OOF_YEARS = [2019, 2020, 2021]

unit_auc = pd.DataFrame({a: [roc_auc_score(y_oof[year_oof == a, u].ravel(), logit_oof[year_oof == a, u].ravel())
                             for u in range(14)] for a in OOF_YEARS}, index=UNITS)
month = start[rows_oof].strftime("%Y-%m").to_numpy()
month_auc = pd.Series({m: roc_auc_score(y_oof[month == m].ravel(), logit_oof[month == m].ravel()) for m in np.unique(month)})

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
heatmap(axes[0], unit_auc, "Validation AUC per unit and year", cmap="RdYlGn", vmin=0.95, vmax=1, fmt="{:.3f}")
axes[1].bar(month_auc.index, month_auc.values, color=["tab:red" if v < 0.985 else "tab:gray" for v in month_auc.values])
axes[1].set_ylim(0.96, 1)
axes[1].set_ylabel("validation AUC")
axes[1].set_title("Per month (red = below 0.985)")
axes[1].tick_params(axis="x", labelrotation=90, labelsize=7)
fig.tight_layout()
plt.show()

# If the true weekly level of each unit were known: shift its logits in that case so the mean probability matches it
true_level = y_oof.mean(2)
low, high = np.full(true_level.shape, -30.0), np.full(true_level.shape, 30.0)
for _ in range(40):
    mid = (low + high) / 2
    too_high = (1 / (1 + np.exp(-(logit_oof + mid[:, :, None])))).mean(2) > true_level
    high, low = np.where(too_high, mid, high), np.where(too_high, low, mid)
shifted = logit_oof + ((low + high) / 2)[:, :, None]
display(pd.DataFrame({"selection 1": [roc_auc_score(y_oof[year_oof == a].ravel(), logit_oof[year_oof == a].ravel()) for a in OOF_YEARS],
                      "with the true weekly level": [roc_auc_score(y_oof[year_oof == a].ravel(), shifted[year_oof == a].ravel()) for a in OOF_YEARS]},
                     index=OOF_YEARS).round(4))
print("weekly level error per unit (root mean square error of the share of ON hours in a case):")
pd.Series(np.sqrt(((p_oof.mean(2) - true_level) ** 2).mean(0)), index=UNITS).round(3).sort_values(ascending=False).to_frame("level error").T
""")

md("""
Three things stand out:

- **The level.** With each unit's true weekly level the AUC would be about 0.998 in all three years. So the order of the
  hours inside a week is nearly right, and what is left is mostly how much a unit runs that week.
- **A few units.** Vinje G3 (0.957-0.984), Haukeli (0.978-0.989) and Hogga (0.981-0.990) are the weakest. Haukeli and Vinje
  G3 also have the largest weekly level errors (table above). Vinje G3 is the last unit to start in its plant.
- **A few months.** July 2020 is the weakest month (0.968) and November 2020 the next (0.981). The mean price in July 2020
  was only 1.4 EUR/MWh, the lowest month of 2015-2021. Low prices alone do not explain it, though: June 2020 was just as low
  (1.45 EUR/MWh) and scores 0.989.

We also looked at SHOP's state from the day before as a possible source. Daily cases share 144 hours, but they agree on only
0.87 of them, and no better at the start of a case (0.866) than later (0.875). So we did not build it as a feature.
""")

# ================================================================ 7 what did not work
md("""
## 7. What did not work

We logged more than 220 experiments. Each changed one thing and was judged by the same rule. Each dot below is one
experiment and the line is the best model so far. Most ideas did not help. The late jump is the physics in 2.5:
""")

code("""
registry["number"] = registry.exp_id.str[1:].astype(int)
scored = registry.dropna(subset=["cv_mean"])
overfit = scored.status.str.contains("overfit")
kept = (scored.status.str.contains("candidate|kept|member of|superseded")
        & ~scored.model_family.isin(["seqnn", "unitnn"]))
best_so_far = scored[kept].set_index("number").cv_mean.cummax()

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.scatter(scored.number[~overfit], scored.cv_mean[~overfit], s=10, c="tab:gray", label="experiment")
ax.scatter(scored.number[overfit], scored.cv_mean[overfit], s=14, c="tab:red", label="overfit (2022 holdout dropped)")
ax.step(best_so_far.index, best_so_far.values, where="post", color="tab:green", label="best model so far")
ax.set_ylim(0.95, 0.996)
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
| adding XGBoost, CatBoost or per-plant models to the tree blend | small gains in 2020 only, below the noise |
| blending only the models we had, without new features (leave-one-year-out weights) | 0.98819, below the plain average at 0.98843 |
| adding the neural network to the tree blend | +0.0005 and public 0.9932, the only blend that passed, but it needs a GPU; replaced by the physics |
| adding the neural network on the corrected features to the trees | +0.00018 at the same weight, below the limit of 0.0002 |
| the on/off schedule from the first MILP | better on validation, worse on 2022 (overfit) |
| head losses and a commitment DP on top of the first LP | within the noise |
| learning the weekly threshold directly with a custom LightGBM objective | about 0.97 on 2019-2021 as a model of its own, far below the full model |
| keeping the first LP next to the corrected one (lpm + lpv) | 0.99055, no gain over lpv alone at 0.99064 |
| storage during the week ("future volume") | strong on its own, adds nothing on top of the other features |
| SHOP's state from the previous daily case | not built: cases agree on only 0.87 of their shared hours, and no better at the start of a case (section 6) |
| more hyperparameter tuning | within the noise |

Two rows need a comment, because the same ideas later worked. The first MILP overfitted and head losses gave nothing as long
as the model let water pass plants at almost no cost. After correction 1 they gave the gains in 2.4. So a result "within the
noise" says something about that idea on top of that model, not about the idea in general.

All experiments with their scores are listed in `experiments/registry.csv` in our repository.
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = ROOT / "Report_v2.ipynb"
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
