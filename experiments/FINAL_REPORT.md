# FINAL REPORT (agent run, branch `agent/auc99`)

**Status: DRAFT, updated while the run continues.** Last update: 2026-10-28 ~16:05 CET.
Numbers come from `experiments/registry.csv` and the experiment folders; `python tools/registry_table.py` prints the
full table.

## 1. Recommended Kaggle selections (choose these 2 by hand; the agent never selects)

| | #1 E0108 | #2 E0081 |
|---|---|---|
| model | plain logit average of E0103 (LightGBM, lr 0.05, 900 rounds, min_data_in_leaf 2000, lambda_l2 10, 3 seeds) and E0106 (two-stage LightGBM with the same regularisation: case-level weekly ON-fraction model, out-of-fold within the training cases, its logit as feature of the hourly model; 3 seeds) | XGBoost (lossguide), eta 0.05, 800 rounds, 127 leaves, 3 seeds |
| features | 177 (base, wv_all, econ, constraints, mix, mix_econ, sys, sys_econ, sys_econ_hv, vol_all, inflow_all, price_shape) + level_z in E0106 | same 177 |
| dev CV 2019 / 2020 / 2021 | 0.98832 / 0.97542 / 0.98946 | 0.98729 / 0.97349 / 0.98738 |
| dev CV mean | **0.98440** (E0088 0.98419: +0.00021, positive in all 3 years) | 0.98272 |
| seed std | members 0.00012 (E0103) and 0.00006 (E0106) | 0.00023 |
| holdout 2022 | **0.98954** (E0088 0.98941, E0103 0.98951) | 0.98862 |
| public LB | 0.99182 (E0088 0.99193, equal within noise) | 0.99123 |
| uses_future_volume | false | false |
| leakage audit (label shuffle, cell, within year) | E0103 0.536, E0106 0.466 | 0.521 |
| notebook reproduction | passed: IDUN 4 cpu / 32 GB, 92.5 min, peak 18.4 GB, Spearman 0.99999999 | passed: IDUN 4 cpu / 32 GB, 40.0 min, peak 14.4 GB, identical |
| notebook | `experiments/E0108_blend_103_106/Short_notebook.ipynb` | `experiments/E0081_xgb72_eta05/Short_notebook.ipynb` |

Why: E0108 has the best dev CV and the best 2022 holdout of all valid candidates and improves on the previous best
(E0088) in every dev year. Two steps led there: stronger leaf regularisation (E0103: +0.0004 vs E0070 in all years,
mostly 2020) and the two-stage weekly level model (E0087/E0106), whose gain is mostly in 2020; on the 2022 holdout the
blend is only +0.0002 over E0070, so the honest expectation for 2024 is "a little better than E0070, more so in a
2020-like year". E0081 is the most different valid model (other library and tree growth) on the same validated
features; it is a hedge if 2024 favours a different model. Both choices come from dev CV and the holdout, not from the
public LB. Other valid, verified models: E0088 (dev 0.98419, holdout 0.98941, public 0.99193), E0103 (dev 0.98345,
holdout 0.98951, public 0.99131), E0085 (dev 0.98331, holdout 0.98931, public 0.99134), E0070 (dev 0.98304, holdout
0.98931, public 0.99135).
Copied to the repo root and re-verified there (28 Oct): `Short_notebook_1.ipynb` = E0108 (IDUN 4 cpu / 32 GB, 84.7 min,
peak 18.4 GB, Spearman 0.99999999, `verify_Short_notebook_1.json`), `Short_notebook_2.ipynb` = E0081 (35.6 min, 13.7 GB,
identical, `verify_Short_notebook_2.json`). If the candidates change, copy and verify again.

## 2. Where we stand versus the Virtual Teams (public LB, 27 Oct)
E0108 public 0.99182 is above every VT: VT1 0.99040 (+0.0014), VT2 0.99022 (+0.0016), VT3 0.97816, ..., VT10 0.50000.
k = 10 of 10 on public. Grade A needs k = 9 (beat VT2). Private (2024) can reshuffle; the margin over VT2 is about 9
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
LGBM+XGB blends (E0056, E0065, E0077, E0091: gains only in 2020, below noise), CatBoost alone (E0071 0.978), LP
dispatch features (E0083), level-model variants (E0089, E0092, E0093).

## 6. Open ideas
- The remaining error is mainly the weekly ON level per unit (oracle: true weekly count + model timing = 0.9936).
  Haukeli alone costs 0.008 AUC in 2020 (its intake-outlet water value order flips after 2019).
- LP dispatch features (E0083) did not help. The two-stage level model (E0087) helps only 2020 alone and in a blend;
  variants (init score E0092, price-rank coupling E0093, XGBoost stage 2 E0089) add nothing.

## 7. All attempts
See `experiments/registry.csv` (printed by `tools/registry_table.py`); to be pasted here at the end of the run.
