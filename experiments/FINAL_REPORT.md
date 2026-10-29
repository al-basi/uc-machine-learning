# FINAL REPORT (agent run, branch `agent/auc99`)

**Status: DRAFT, updated while the run continues.** Last update: 2026-10-29 ~14:45 CET.
Numbers come from `experiments/registry.csv` and the experiment folders; `python tools/registry_table.py` prints the
full table.

## 1. Recommended Kaggle selections (choose these 2 by hand; the agent never selects)

| | #1 E0147 | #2 E0151 |
|---|---|---|
| model | plain logit average of E0140 (LightGBM, lr 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, lambda_l2 10, 3 seeds) and E0141 (two-stage LightGBM level model, same regularisation, stage-1 weekly ON-fraction logits of all 14 units as features (level_cross); 3 seeds) | plain logit average of E0149 (XGBoost lossguide, eta 0.05, 800 rounds, 127 leaves, 3 seeds) and E0150 (two-stage level model with level_cross and an XGBoost stage 2; 3 seeds) |
| features | the 177 E0070 features + `lpm` (16): effective margin from a full-system LP per case (price - intake water value - shadow value of water in intake vs outlet, from the duals of the reservoir balances), LP power fraction, and run / rolling / daily statistics of that margin | same (177 + lpm) |
| dev CV 2019 / 2020 / 2021 | 0.99022 / 0.98488 / 0.99020 | 0.98980 / 0.98536 / 0.98990 |
| dev CV mean | **0.98843** (previous #1 E0133 0.98476: +0.0037, positive in all 3 years) | **0.98835** (previous #2 E0135 0.98365: +0.0047, all 3 years) |
| seed std | members 0.00013 (E0140), 0.00012 (E0141) | members 0.00004 (E0149), 0.00010 (E0150) |
| holdout 2022 | **0.98979** (E0133 0.98964) | 0.98938 (E0135 0.98877) |
| public LB | 0.99278 (E0133 0.99196) | 0.99243 |
| uses_future_volume | false | false |
| leakage audit (label shuffle, cell, within year) | E0140 0.544, E0141 0.477 | E0149 0.529, E0150 0.487 |
| notebook reproduction | passed: IDUN 4 cpu / 32 GB, 93.7 min, peak 20.7 GB, Spearman 0.99999999 | passed: IDUN 4 cpu / 32 GB, 85.5 min, peak 21.9 GB, Spearman 0.99999996 |
| notebook | `experiments/E0147_blend_140_141/Short_notebook.ipynb` = root `Short_notebook_1.ipynb` | `experiments/E0151_blend_149_150/Short_notebook.ipynb` = root `Short_notebook_2.ipynb` |

Why: E0147 has the best dev CV and the best 2022 holdout of all valid candidates. The step that made it is a physics
model, not tuning: a linear program of the whole Tokke-Vinje system per case (src/shop_milp.py: 17 reservoirs, rivers,
tunnels, 14 units with p_min / p_max and start costs, min flow and min volume) whose objective charges each MWh the end
water value of the plant's intake (on 2015-2018 this matches SHOP far better than valuing stored water with energy
equivalents). The duals of the reservoir balances say how much extra water is worth in each reservoir and hour; the
resulting effective margin captures the Vinjevatn coupling of Vinje / Haukeli / Tokke and spill pressure that the
per-row features could not see. Gain in every dev year, most in 2020 (+0.0085). E0151 applies the same features to the
XGBoost family (other library, other tree growth): nearly the same dev CV, a slightly lower holdout, so it is the
hedge. Weak spot of both: Haukeli on 2022 (per-unit AUC -0.008 to -0.020 vs the models without lpm) although it gains
in every dev year, so it was not "fixed" (that would tune on the holdout).
The MILP schedule itself (group `milp`, E0138/E0139/E0144) gave +0.0026 on dev but a lower 2022 holdout (overfit by the
rule, Haukeli again) and adds nothing on top of the LP margin (E0148, noise). Other valid, verified models: E0133
(dev 0.98476, holdout 0.98964, public 0.99196), E0135 (0.98365, 0.98877), E0108 (0.98440, 0.98954, 0.99182), E0081
(0.98272, 0.98862, 0.99123).
Root copies, re-verified on IDUN (4 cpu / 32 GB, network blocked): `Short_notebook_1.ipynb` = E0147 (102.8 min, peak
20.7 GB, Spearman 0.99999999, `verify_Short_notebook_1.json`), `Short_notebook_2.ipynb` = E0151 (86.5 min, 21.9 GB,
Spearman 0.99999996, `verify_Short_notebook_2.json`).

## 2. Where we stand versus the Virtual Teams (public LB, 27 Oct)
E0147 public 0.99278 is above every VT: VT1 0.99040 (+0.0024), VT2 0.99022 (+0.0026), VT3 0.97816, ..., VT10 0.50000.
k = 10 of 10 on public. Grade A needs k = 9 (beat VT2). Private (2024) can reshuffle; the margin over VT2 is about 14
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
