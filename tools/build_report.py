"""Write Report.ipynb (the long notebook / report) at the repo root and execute it so the outputs are saved.

    python tools/build_report.py [--no-exec]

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

**TDT4173 Modern Machine Learning, course project report (long notebook).**
Team: `[<group nr>] <team name>`, `<full names>`, `<student IDs>` *(TODO: fill in)*

This notebook is the report. It is not meant to be re-run by the graders (all outputs are saved); the two short
notebooks `Short_notebook_1.ipynb` and `Short_notebook_2.ipynb` reproduce our two selected Kaggle submissions.

## Summary

* **Task.** For each one-week case (168 hours) predict, for each of the 14 generating units, the probability that
  SINTEF's hydropower optimiser SHOP commits the unit (ON) in each hour. Metric: micro ROC AUC over all
  case x unit x hour cells.
* **Result.** Our final model reaches **0.988 AUC on our validation years 2019-2021**, **0.990 on the untouched 2022
  holdout** and **0.993 on the public leaderboard**.
* **Main idea.** A unit runs when the power price is above the value of the water it uses. The given water values
  explain most of it, but which water value applies depends on the whole river system (a small buffer lake, spill,
  minimum flows). We therefore built our **own small optimisation model of the whole system** (a linear program per
  case), and fed its *effective margin* per unit and hour to gradient boosted trees. That single step gave the largest
  gain after the basic features (+0.004 AUC, positive in every validation year).
* **Process.** 176 recorded experiments, each changing one thing, each judged by the same purged cross-validation and
  acceptance rule (section 3). Instead of listing them one by one, section 1 shows the whole search in one figure,
  and section 9 groups all attempts into idea families. The full table is in the appendix.

| | Selection 1 (`Short_notebook_1`) | Selection 2 (`Short_notebook_2`) |
|---|---|---|
| model | LightGBM + two-stage LightGBM "level" model, averaged | XGBoost + two-stage XGBoost level model, averaged |
| dev CV 2019 / 2020 / 2021 (mean) | 0.9902 / 0.9849 / 0.9902 (**0.9884**) | 0.9898 / 0.9854 / 0.9899 (**0.9884**) |
| holdout 2022 | **0.9898** | 0.9894 |
| public LB | 0.9928 | 0.9924 |
| notebook runtime (4 CPU, 32 GB, offline) | 103 min, peak 20.7 GB RAM | 87 min, peak 21.9 GB RAM |
""")

code("""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 90)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})

DATA = Path("data")
REG = pd.read_csv("experiments/registry.csv", dtype=str).fillna("")
for c in ["cv_2019", "cv_2020", "cv_2021", "cv_mean", "seed_std", "holdout_2022", "public_lb"]:
    REG[c] = pd.to_numeric(REG[c], errors="coerce")
REG["n"] = REG.exp_id.str[1:].astype(int)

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
price = pd.read_csv(DATA / "kernel/Historical_day_ahead_price_2015_2025.csv", index_col=0, parse_dates=True).iloc[:, 0]
price = price.resample("h").mean()
wv = pd.read_csv(DATA / "kernel/Synthetic_water_value_2015_2024.csv", index_col=0, parse_dates=True)
start = pd.DatetimeIndex(uc.starttime)
P = price.reindex(start.repeat(H) + pd.to_timedelta(np.tile(np.arange(H), len(start)), unit="h")).to_numpy().reshape(-1, H)
WV_END = wv.reindex(start.normalize() + pd.Timedelta(days=7)).to_numpy()          # end-of-week water values
WV_COL = {r: i for i, r in enumerate(wv.columns)}
print(f"{len(uc)} training cases ({start.min():%Y-%m-%d} to {start.max():%Y-%m-%d}), {len(REG)} recorded experiments")
""")

md("""
## 1. The whole search in one figure

Every dot is one experiment (dev CV = mean AUC over the validation years 2019, 2020 and 2021, 3 seeds). The step line
is the best valid model so far. Most attempts did not pass our acceptance rule; that is expected and they are kept in
the registry. The annotated steps are the ones that mattered.
""")

code("""
def outcome(s):
    s = s.lower()
    if "overfit" in s:
        return "overfit (holdout dropped)"
    if any(k in s for k in ["best candidate", "candidate", "member of e0147", "member of e0151"]):
        return "kept / final candidate"
    if any(k in s for k in ["dropped", "noise", "below noise", "borderline"]):
        return "no gain (dropped)"
    return "kept as step / member / measurement"

REG["outcome"] = REG.status.map(outcome)
MILESTONES = [("E0001", "baseline: price vs\\nintake water value"), ("E0004", "water values of\\nall reservoirs"),
              ("E0012", "start-cost economics\\nof runs above threshold"), ("E0046", "mixed thresholds\\n(Vinjevatn buffer)"),
              ("E0070", "all groups +\\nlower learning rate"), ("E0108", "two-stage weekly\\nlevel model"),
              ("E0133", "level model sees\\nall 14 units"), ("E0147", "LP effective margin\\n(system optimisation)")]
colors = {"kept / final candidate": "tab:green", "kept as step / member / measurement": "tab:blue",
          "no gain (dropped)": "lightgray", "overfit (holdout dropped)": "tab:red"}
d = REG.dropna(subset=["cv_mean"]).sort_values("n")
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4]})
for a, lo in ((ax, 0.90), (ax2, 0.975)):
    for k, c in colors.items():
        m = d.outcome == k
        a.scatter(d.n[m], d.cv_mean[m], s=18, c=c, label=k, zorder=3, edgecolor="k" if c != "lightgray" else "none",
                  linewidth=0.3)
    valid = d[d.outcome.isin(["kept / final candidate", "kept as step / member / measurement"]) & (d.model_family != "seqnn")]
    best = valid.set_index("n").cv_mean.cummax().reindex(range(1, d.n.max() + 1)).ffill()
    a.step(best.index, best.values, where="post", color="k", lw=1.2, label="best valid so far")
    a.set_ylim(lo, 0.99)
    a.set_xlabel("experiment number (time order)")
ax.set_ylabel("dev CV AUC (2019-2021)")
ax.set_title("All 176 experiments")
ax.legend(fontsize=8, loc="lower right")
ax2.set_xlim(40, 178)
ax2.set_title("Zoom: from 0.975 up")
for e, txt in MILESTONES:
    r = d[d.exp_id == e].iloc[0]
    a = ax if r.n < 40 else ax2
    a.annotate(txt, (r.n, r.cv_mean), xytext=(8, -28 if a is ax else -32), textcoords="offset points",
               fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=0.6))
fig.tight_layout()
plt.show()
""")

md("""
| step | experiment | what changed | dev CV |
|---|---|---|---|
| baseline | E0001 | LightGBM on price, intake water value, storage, inflow (18 features) | 0.916 |
| 1 | E0004 | price minus the water value of *every* reservoir group | 0.972 |
| 2 | E0012 | economics of runs above the threshold (run length, margin sum vs start cost) | 0.977 |
| 3 | E0046 | thresholds that mix two water values (Vinje and Tokke share a small buffer lake) | 0.980 |
| 4 | E0070 | remaining feature groups together, learning rate 0.05 | 0.983 |
| 5 | E0108 | blend with a two-stage model that first predicts each unit's weekly ON level | 0.984 |
| 6 | E0133 | the level model sees the predicted level of all 14 units | 0.985 |
| 7 | **E0147** | effective margin from a linear program of the whole river system, in both models | **0.988** |
""")

md("""
## 2. Data and exploratory analysis

**Domain.** The labels are SHOP's planned commitment decisions for 17 reservoirs, 9 plants and 14 units, one case per
day (2015-2022 training, 2023-2024 test). SHOP maximises market income minus the value of the water it uses; the
value of stored water at the end of the week is given (the *water value*, EUR/MWh). So a unit should run in hours where
the price exceeds the water value of its water, adjusted for start costs and for what happens in the rest of the
river system.

**Intuitive checks we made** (details in `experiments/REPORT_NOTES.md`): the water value columns come in 9 identical
groups that match the hydraulic sub-systems; water values act directly as EUR/MWh thresholds (converting them with
energy equivalents makes them worse); the given storage is the *realised* history, not SHOP's planned trajectory;
`total_calculation_time` exists only for training cases and was dropped; two storage series are constant
placeholders and were excluded.
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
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

bins = np.linspace(-40, 40, 33)
for u in ["Byrte_G1", "Songa_G1", "Tokke_G1", "Hogga_G1", "Vinje_G1", "Haukeli_G1"]:
    k = UNITS.index(u)
    m = (P - WV_END[:, [WV_COL[INTAKE[plant(u)]]]]).ravel()
    y = Y[:, k].ravel()
    idx = np.digitize(m, bins)
    rate = [y[idx == b].mean() if (idx == b).sum() > 200 else np.nan for b in range(1, len(bins))]
    axes[1].plot((bins[1:] + bins[:-1]) / 2, rate, label=f"{u} (AUC {roc_auc_score(y, m):.3f})")
axes[1].axvline(0, color="k", lw=0.8)
axes[1].set_xlabel("price - end water value of the unit's intake reservoir (EUR/MWh)")
axes[1].set_ylabel("share ON")
axes[1].set_title("The basic rule: run when price > water value")
axes[1].legend(fontsize=7.5)
fig.tight_layout()
plt.show()
""")

md("""
**What we see.** The ON share varies strongly between units (Vinje G3 0.26, Lio 0.75) and years (2022 is the lowest).
For most units the share ON jumps from about 0 to about 1 where the price crosses the intake water value, which is
the rule SHOP follows. For **Vinje** and **Haukeli** (and partly Tokke) the curve is much flatter: their decision depends on more than
their own reservoir. Both discharge into Vinjevatn, a small buffer lake (9 Mm3) above Tokke. This is the observation
that drove most of our feature engineering, ending with the system optimisation model in section 4.

The year matters too. Haukeli's ON share fell from 0.87 (2015) to 0.14 (2022), when its own water became much more
valuable than the water in the lake below it. Any model has to work across such regime changes, which is why we
validate on whole years (next section).
""")

code("""
k = UNITS.index("Haukeli_G1")
yrs = np.unique(year)
diff = WV_END[:, WV_COL["Vatjern"]] - WV_END[:, WV_COL["Vinjevatn"]]
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(yrs, [Y[year == y, k].mean() for y in yrs], color="tab:blue", alpha=0.7, label="Haukeli share ON")
ax.set_ylabel("share ON")
ax2 = ax.twinx()
ax2.plot(yrs, [np.median(diff[year == y]) for y in yrs], "o-", color="tab:red",
         label="water value Vatjern - Vinjevatn (median)")
ax2.set_ylabel("EUR/MWh", color="tab:red")
ax2.grid(False)
fig.legend(fontsize=8, loc="upper right", bbox_to_anchor=(0.88, 0.88))
ax.set_title("Regime change for Haukeli")
fig.tight_layout()
plt.show()
""")

md("""
## 3. Validation design

* Consecutive cases overlap in 144 of 168 hours, so a random split would leak. We use **purged year folds**: train on
  every other year, validate on 2019, 2020 and 2021 in turn, with 7 days removed around each validation year.
  **2022 is a holdout**, looked at only for experiments that already passed on 2019-2021, and every look was logged.
* **Acceptance rule** for every experiment (decided before we started): the dev CV gain must be at least
  max(0.0002, 2 x seed standard deviation) over 3 seeds and positive in at least 2 of 3 years; the 2022 holdout must
  not drop (otherwise the gain counts as overfit); a run with labels shuffled within each year must give AUC about
  0.5 (leakage audit); and the model must be reproducible by a self-contained notebook.
* The public leaderboard was **never** used to choose between models.
""")

md("""
## 4. Feature engineering

Rows are (case, unit, hour): 2,922 cases x 14 units x 168 hours = 6.9 million training rows. Every feature is built
from the inputs of the case week only (prices, inflows, start storage, start and end water values, constraints and
the topology file). Features came in groups, selected greedily by dev CV (one group per round):

| group | features | idea | dev gain when added |
|---|---|---|---|
| `base` | 18 | unit, time, price level and shape, intake water value, price minus water value | baseline 0.916 |
| `wv_all` | 27 | price minus the water value of all 9 water value groups | +0.056 |
| `econ` | 29 | runs of hours above the threshold: length, margin sum x capacity / start cost, rolling and daily margins | +0.005 |
| `constraints` | 14 | minimum flow and minimum volume constraints, headroom | +0.002 |
| `mix`, `sys` (+ econ) | 34 | thresholds between two water values (Totak-Vinjevatn, Vatjern-Vinjevatn) | +0.003 |
| storage, inflow, price shape | 43 | small gains that only passed together | +0.002 |
| **`lpm`** | 16 | **effective margin from a linear program of the whole system** | **+0.004** |

**The effective margin (the step that mattered most).** SHOP itself solves an optimisation problem. We wrote a small
version of it (`shop_milp` code in the short notebooks): per case one linear program over 168 hours with all 17
reservoir balances, rivers, tunnels, the 14 units with their capacities and start costs, minimum flows and volumes and
the week's inflows; each MWh produced is charged the end water value of the plant's intake. The solver also returns
the *shadow price* of water in every reservoir and hour, i.e. what one more cubic metre would be worth there. From it,

  `effective margin = price - intake water value - (shadow price at intake - shadow price at outlet) per MWh`,

which is the threshold SHOP effectively faces when the network binds (Vinjevatn full or empty, spill, minimum flow).
Solving all 3,647 cases takes about two minutes, so the short notebooks compute it from the raw data. The figure shows
why it works: as a single feature it ranks hours better than the plain intake margin for exactly the units that
depend on the rest of the system.
""")

code("""
z = np.load("cache/lpm_v1.npz")
pos = {k: i for i, k in enumerate(z["key"])}
rows_lp = np.array([pos[k] for k in start.asi8])
LPM = z["m"][rows_lp]
res = []
for k, u in enumerate(UNITS):
    y = Y[:, k].ravel()
    res.append({"unit": u, "price - intake water value": roc_auc_score(y, (P - WV_END[:, [WV_COL[INTAKE[plant(u)]]]]).ravel()),
                "LP effective margin": roc_auc_score(y, LPM[:, k].ravel())})
res = pd.DataFrame(res).set_index("unit")
ax = res.plot.barh(figsize=(9.5, 5), color=["lightgray", "tab:green"], width=0.75)
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
ax.set_xlim(0.7, 1.0)
ax.set_xlabel("single-feature AUC over all training cases (no model)")
ax.set_title("One number per unit and hour: plain margin vs LP effective margin")
ax.invert_yaxis()
plt.tight_layout()
plt.show()
res.round(3).T
""")

md("""
We also tried the full mixed-integer version (exact on/off decisions). Its schedule improved dev CV by +0.0026 but
*lowered* the 2022 holdout, so by our rule it was overfit and dropped; the LP relaxation's prices turned out to be the
robust part. Further variants (shadow prices of key reservoirs, the LP re-solved at other water values, head-loss
corrections, single-unit and plant-level commitment dynamic programs) did not pass the rule (section 9).
""")

md("""
## 5. Models

We tried six predictor types on the same folds. Gradient boosted trees on the engineered rows were clearly best; the
two-stage "level" model was the most useful structural change.

* **Two-stage level model.** An error analysis showed that most remaining error is the *weekly level* (how many hours a
  unit runs), not the timing: with the true weekly ON count and our hourly ranking the AUC would be 0.994. Stage 1
  predicts each unit's weekly ON share from weekly aggregates (fitted out-of-fold inside the training years); stage 2
  is the hourly model with the stage-1 predictions **of all 14 units** as features, so each unit sees how busy the rest
  of the system is expected to be.
* **Sequence neural network** (dilated 1D CNN + BiGRU over the 168 hours, all 14 units jointly) and CatBoost were
  weaker and never helped in a blend.
""")

code("""
fam = {"prior": "unit x hour prior", "unit_logit": "logistic regression (per unit)", "seqnn": "sequence NN (CNN + BiGRU)",
       "catboost": "CatBoost", "xgb": "XGBoost", "lgbm": "LightGBM", "lgbm_level": "two-stage level model (LightGBM)",
       "lgbm_per_plant": "LightGBM per plant", "blend": "blend of two models"}
t = (REG[REG.model_family.isin(fam)].dropna(subset=["cv_mean"]).sort_values("cv_mean").groupby("model_family").tail(1)
     .assign(family=lambda x: x.model_family.map(fam)).sort_values("cv_mean"))
t[["family", "exp_id", "cv_2019", "cv_2020", "cv_2021", "cv_mean"]].rename(columns={"exp_id": "best experiment"}).round(4)
""")

md("""
*(The best XGBoost level model, E0150, is listed under its blend E0151; the best LightGBM level model is E0141.)*

## 6. Hyperparameters (how the hard-coded values were found)

* Features mattered far more than parameters: an Optuna search (TPE with pruning, 2 studies, about 30 trials each)
  found at most +0.0007, and its best parameters did not pass the acceptance rule on the final features.
* The values in the notebooks come from single changes that passed the rule: learning rate 0.1 -> 0.05 with 900 rounds,
  `min_data_in_leaf` 500 -> 2000 and `lambda_l2` 1 -> 10 (stronger regularisation, +0.0004 in every year). Lower
  learning rates, other leaf counts, feature/bagging fractions, more bins, path smoothing and recency weights were
  tried and gave nothing.
* Final LightGBM: lr 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction 0.8, bagging 0.7,
  lambda_l2 10, 3 seeds. XGBoost mirrors it (eta 0.05, 800 rounds, lossguide with 127 leaves). The mixed-threshold
  weights were chosen on 2015-2018 only (inside every fold's training data), not fitted per fold.
""")

md("""
## 7. Model interpretation

SHAP values (LightGBM's exact tree contributions) and partial dependence for **E0140**, the LightGBM member of the
final blend, trained on the 2021 fold's training years and explained on 300,000 validation rows of 2021.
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
axes[1].set_title("Share per feature group")
fig.tight_layout()
plt.show()
""")

code("""
pdp = pd.read_csv(I / "pdp.csv")
shift = pd.read_csv(I / "price_shift.csv")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
for u, d in pdp[pdp.feature == "lpm_m"].groupby("unit"):
    axes[0].plot(d.value, d.p_on, label=u)
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_xlabel("LP effective margin (EUR/MWh), all other features fixed")
axes[0].set_ylabel("mean predicted P(ON)")
axes[0].set_title("Partial dependence on the effective margin")
axes[0].legend(fontsize=7.5)
for u, d in shift.groupby("unit", sort=False):
    axes[1].plot(d["shift"], d.p_on, label=u, ls="--" if u.endswith(("G2", "G3", "G4")) else "-")
axes[1].set_xlabel("constant added to every hourly price (EUR/MWh), all features rebuilt")
axes[1].set_ylabel("mean predicted P(ON)")
axes[1].set_title("What-if: response to a price shift")
axes[1].legend(fontsize=6, ncol=2)
fig.tight_layout()
plt.show()
""")

md("""
**Reading.** (Filled in from the saved outputs above; see `experiments/REPORT_NOTES.md`, section 5.)
The partial dependence shows the expected physics: the predicted ON probability rises steeply around an effective
margin of zero. A single-feature PDP understates the effect because many features carry the same information, so we
also shift *all prices* and rebuild every feature: every unit responds smoothly and monotonically, and the order in
which units switch on reproduces SHOP's start order (Tokke G1 > G3 > G4 > G2, Vinje G1 > G2 > G3).
""")

md("""
## 8. Ensembling and final selection

* Each model is averaged over 3 seeds. The final models average two structurally different members in logit space
  with **equal weights**; fitted blend weights were never better on held-out years.
* **Selection 1 (E0147)**: LightGBM + two-stage LightGBM level model, both with the effective margin. Best dev CV and
  best 2022 holdout of all valid models.
* **Selection 2 (E0151)**: the same design in XGBoost (a different library and tree growth), nearly as good, as a
  hedge against model-specific errors on the private (2024) data.
* Both pass the leakage audit (label shuffle AUC 0.48-0.54) and are reproduced by the short notebooks offline on
  4 CPU cores and 32 GB RAM in under 2 hours.
""")

code("""
sel = {"E0147": "Selection 1", "E0151": "Selection 2", "E0133": "previous best", "E0070": "earlier best (E0070)"}
plain = {"E0147": [0.99022, 0.98488, 0.99020], "E0151": [0.98980, 0.98536, 0.98990]}   # plain-average blends
rows = []
for e, name in sel.items():
    r = REG[REG.exp_id == e].iloc[0]
    f = plain.get(e, [r.cv_2019, r.cv_2020, r.cv_2021])
    rows.append({"model": f"{name} ({e})", "2019": f[0], "2020": f[1], "2021": f[2], "dev mean": np.mean(f),
                 "holdout 2022": r.holdout_2022, "public LB": r.public_lb})
pd.DataFrame(rows).set_index("model").round(4)
""")

md("""
## 9. Everything we tried, grouped by idea

Each row is one family of ideas; *passed* counts experiments that met the acceptance rule (as a step, a blend member
or a final candidate). The complete list with every number is in the appendix and in `experiments/registry.csv`.
""")

code("""
def family(r):
    c, m = r.change.lower(), r.model_family
    if m in ("prior", "unit_logit"):
        return "1 simple references (prior, logistic regression)"
    if m == "seqnn":
        return "8 sequence neural network"
    if m in ("catboost", "xgb"):
        return "7 other tree libraries (XGBoost, CatBoost)"
    if m in ("blend", "stack", "postproc"):
        return "9 blends, stacking, post-processing"
    if m in ("lgbm_level", "lgbm_per_plant"):
        return "6 model structure (level model, per plant)"
    if m in ("optuna", "lgbm_linthr"):
        return "5 hyperparameter search / learned thresholds"
    if any(k in c for k in ("milp", "lpm", "lp ", "lp_", "lpsys", "lpmf", "lpmx", "lpmw", "ucdp", "pdp", " hl ")):
        return "4 system optimisation features (LP / MILP / DP)"
    if any(k in c for k in ("learning_rate", "leaves", "min_data", "lambda", "bagging", "feature_fraction", "max_bin",
                            "path_smooth", "extra_trees", "params", "recency", "rounds", "monotone", "seeds")):
        return "5 hyperparameter search / learned thresholds"
    if any(k in c for k in ("mix", "sys", "haukeli", "hogga")):
        return "3 physics thresholds (mixed water values)"
    return "2 feature groups and selection"

REG["family"] = REG.apply(family, axis=1)
passed = REG.outcome.isin(["kept / final candidate", "kept as step / member / measurement"]) & ~REG.status.str.contains("measurement|study|reference|screen")
fam_t = REG.assign(passed=passed).groupby("family").agg(experiments=("exp_id", "size"), passed=("passed", "sum"),
                                                          best_dev_cv=("cv_mean", "max"),
                                                          ids=("exp_id", lambda s: f"{s.iloc[0]}-{s.iloc[-1]}"))
fam_t.index = fam_t.index.str[2:]
fam_t.round(4)
""")

md("""
**What did not work, and why we think so.**
* *Stacking* a second-level model on out-of-fold predictions: dev up, holdout down (overfit).
* *The exact MILP schedule as features*: dev up, holdout down for Haukeli (overfit); its LP relaxation was robust.
* *Blending more model families* (XGBoost, CatBoost, NN, per-plant): gains only in the low-price year 2020, never
  above the noise threshold.
* *Within-week realised storage* ("future volume", allowed by the course): strong alone, but adds nothing once the
  economic features are in (ablation -0.00003), so the final models do not use it.
* *Hyperparameter tuning* beyond regularisation: within noise.

## 10. Leakage, reproducibility and limitations

* Leakage audit: with labels shuffled within each year the models score 0.48-0.54 (chance), so no label information
  leaks through features or folds. No feature uses labels of other cases or `total_calculation_time`.
* Reproducibility: each short notebook contains all code, starts from the raw files, runs offline and was executed in
  a fresh environment on 4 CPU cores / 32 GB RAM; its predictions match our submission (Spearman 0.99999999).
* Limitations: the weakest units are Haukeli (AUC about 0.96 in every year) and Vinje G3 in 2020 (0.94). Both depend on
  water values that changed regime over the years, and the private test years (2023-2024) may shift further.
""")

md("""
## Appendix: all 176 experiments

`dev` = mean dev CV (blends: leave-one-year-out weighted), `hold` = 2022 holdout (only computed after a dev pass).
""")

code("""
pd.set_option("display.max_rows", 300)
app = REG[["exp_id", "family", "change", "cv_mean", "holdout_2022", "status"]].copy()
app["family"] = app.family.str[2:]
app.columns = ["id", "family", "change versus parent", "dev", "hold", "status"]
app.style.format({"dev": "{:.4f}", "hold": "{:.4f}"}, na_rep="").hide(axis="index").set_properties(**{"font-size": "8pt"})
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
                        "--ExecutePreprocessor.timeout=1800", "--ExecutePreprocessor.kernel_name=ucml", str(out)], cwd=ROOT,
                       check=True, env={**os.environ, "JUPYTER_PATH": str(ROOT / ".venv/share/jupyter")})
        nb = nbf.read(out, as_version=4)       # executed with the repo venv kernel; keep a generic kernelspec
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, out)
        print("executed", out)


if __name__ == "__main__":
    main()
