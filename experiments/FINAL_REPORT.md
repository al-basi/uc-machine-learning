# FINAL REPORT (agent run, branch `agent/auc99`)

**Status: DRAFT, updated while the run continues.** Last update: 2026-10-27 ~18:35 CET.
Numbers come from `experiments/registry.csv` and the experiment folders; `python tools/registry_table.py` prints the
full table.

## 1. Recommended Kaggle selections (choose these 2 by hand; the agent never selects)

| | #1 E0070 | #2 E0081 |
|---|---|---|
| model | LightGBM, lr 0.05, 900 rounds, 127 leaves, 3 seeds | XGBoost (lossguide), eta 0.05, 800 rounds, 127 leaves, 3 seeds |
| features | 177 (base, wv_all, econ, constraints, mix, mix_econ, sys, sys_econ, sys_econ_hv, vol_all, inflow_all, price_shape) | same 177 |
| dev CV 2019 / 2020 / 2021 | 0.98837 / 0.97215 / 0.98859 | 0.98729 / 0.97349 / 0.98738 |
| dev CV mean (3 seeds) | **0.98304** | 0.98272 |
| seed std | 0.00011 (6 seeds with E0076: about 0.0001) | 0.00023 |
| holdout 2022 | **0.98931** | 0.98862 |
| public LB | 0.99135 | 0.99123 |
| uses_future_volume | false | false |
| leakage audit (label shuffle, cell, within year) | 0.541 | 0.521 |
| notebook reproduction | passed: IDUN 4 cpu / 32 GB, 34.1 min, peak 13.3 GB, Spearman 0.99999977 | passed: IDUN 4 cpu / 32 GB, 40.0 min, peak 14.4 GB, identical |
| notebook | `experiments/E0070_lgbm_combo_all/Short_notebook.ipynb` | `experiments/E0081_xgb72_eta05/Short_notebook.ipynb` |

Why: E0070 has the best dev CV and the best 2022 holdout of all valid candidates, it improved over its parent in all
three dev years, and it is very seed-stable. E0081 is the most different valid model (other library and tree
growth; E0081 replaced E0072 at 18:30 on dev +0.0007 and holdout +0.0001) on the same validated features; it is close on dev and holdout and gives a hedge if the private year (2024)
favours a different model. Both choices come from dev CV and the holdout, not from the public LB.
(TODO before stopping: copy both to repo root as Short_notebook_1.ipynb / Short_notebook_2.ipynb and re-verify.)

**Under evaluation (18:35):** E0088 = plain average of E0070 and the two-stage weekly level model E0087: dev 0.98419
(+0.0008, gain mostly 2020), holdout 0.98941. E0085 (E0070 at lr 0.025): dev 0.98331 (+0.00027, 3/3 folds). If they
verify, #1 may change.

## 2. Where we stand versus the Virtual Teams (public LB, 27 Oct)
E0070 public 0.99135 is above every VT: VT1 0.99040 (+0.0010), VT2 0.99022 (+0.0011), VT3 0.97816, ..., VT10 0.50000.
k = 10 of 10 on public. Grade A needs k = 9 (beat VT2). Private (2024) can reshuffle; the margin over VT2 is about 5
times the VT1-VT2 gap.

## 3. How the hard-coded hyperparameters were found
- Feature groups: greedy forward selection on dev CV, one group per round, noise threshold max(0.0002, 2 x seed std)
  and positive in >= 2 of 3 folds (rounds 1-4: E0004-E0026; physics thresholds E0042-E0047; rounds 5-6: E0066-E0075;
  combination E0069/E0070).
- LightGBM: num_leaves 127, min_data_in_leaf 500, feature_fraction 0.8, bagging 0.7, L2 1.0 are hand-set defaults
  from E0001, never beaten by more than noise (Optuna E0031 +0.0007 on E0018 features, E0055 transfer +0.0002).
  lr 0.05 / 900 rounds from E0049 (lower lr: +0.0006 in all folds and a much lower seed variance).
- XGBoost parameters mirror the LightGBM ones (E0029): lossguide, 127 leaves, min_child_weight 50, subsample 0.7,
  colsample 0.8, lambda 1, eta 0.1, 400 rounds.
- Mixed water value thresholds (mix, sys groups): fixed grids chosen by single-feature AUC on 2015-2018 only (years in
  every fold's training set), not fitted on labels per fold.

## 4. Leakage audit
- Label shuffle within year (cell level, expect about 0.5): E0012 0.508, E0018 0.523, E0046 0.491, E0069 0.485,
  E0070 0.541.
- Feature provenance: only inputs of the case week (price, inflow, start storage, start/end water values, constraints,
  topology); the 24 h before the start only in the dropped prehist group; `total_calculation_time` never used; no
  labels of other cases; within-week storage only in the flagged volume_future group, which is not in the candidates.
- Gain in every year: E0070 vs E0046 positive in 2019, 2020 and 2021.
- uses_future_volume ablation: volume_future adds +0.0170 on the 18-feature baseline (E0011), +0.00105 on E0018,
  +0.0008 on E0046 (E0058), -0.00003 on E0070 (E0073): its information is covered by the other features.
- Holdout protocol deviation: until 13:30 the holdout was computed for every experiment by default (see STATE.md);
  no non-passing experiment was selected because of it.

## 5. What did not work
Stacking (E0028, overfit on holdout), per-plant models (E0038), sequence NN alone (best E0053 0.970) and in blends,
fold-fitted linear thresholds (E0052), monotone constraints (E0057), dropping 2015-2016 (E0062), water budget hours
(E0064, E0075), weekly margin quantiles (E0059), previous-day prices (E0040, E0074), unit-order post-processing,
LGBM+XGB blends (E0056, E0065, E0077: gains only in 2020, below noise), CatBoost alone (E0071 0.978).

## 6. Open ideas
- The remaining error is mainly the weekly ON level per unit (oracle: true weekly count + model timing = 0.9936).
  Haukeli alone costs 0.008 AUC in 2020 (its intake-outlet water value order flips after 2019).
- An LP / greedy dispatch per case with reservoir balances (AGENT_GOAL 9.8) is the untried family most likely to help.

## 7. All attempts
See `experiments/registry.csv` (printed by `tools/registry_table.py`); to be pasted here at the end of the run.
