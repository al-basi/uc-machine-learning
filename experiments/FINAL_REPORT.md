# FINAL REPORT (agent run, branch `agent/auc99`)

## Update 2026-11-03: new recommendation (replaces section 1 below)

Recommended Kaggle selections (choose these 2 by hand; the agent never selects). Chosen on dev and holdout, not on public.

| | #1 E0226 | #2 E0224 |
|---|---|---|
| model | plain logit average of E0222 (LightGBM) and E0223 (two-stage LightGBM), 3 seeds each | the same on E0219 + E0220 |
| physics features | `lpt`, `milpq`: priced dumps, head losses with the feeding tunnel, convex PQ curves in the MILP | `lpl`, `milpl`: priced dumps, head losses |
| dev 2019 / 2020 / 2021 | 0.99433 / 0.99124 / 0.99544 | 0.99426 / 0.99048 / 0.99472 |
| dev mean | **0.99367** | 0.99316 |
| holdout 2022 | **0.99320** | 0.99293 |
| public, reference run / notebook output | **0.99602** / 0.99599 | 0.99565 / 0.99563 |
| shuffle (cell, within year, one seed, one permutation), plain / two-stage | 0.521 / 0.476 | 0.512 / 0.483 |
| notebook on IDUN, 4 cpu, 32 GB, network blocked | passed: 286 min, 15.75 GB, Spearman 0.99939 | passed: 196 min, 15.75 GB, Spearman 0.99947 |
| notebook | `experiments/E0226_blend_222_223/Short_notebook.ipynb` | `experiments/E0224_blend_219_220/Short_notebook.ipynb` |

The gain since E0147 (dev 0.98843, holdout 0.98979, public 0.99278) comes from three corrections to the LP and MILP, with no numbers fitted to the labels.
Both selections use LightGBM, so they are not diverse in library. XGBoost on the new features was not run. The shuffle score of the plain model on 2019 stays at 0.57-0.58 with this one permutation, and the two-stage model gets 0.41-0.46 on the same year. Other permutations were not run for the trees.

E0225 (unit NN on `lpl`, `milpl`): dev 0.98879 vs 0.98145 on the old features. In E0224 at the fixed weight 0.1: +0.00018, below the limit of 0.0002, so not used.

Not done, waiting for the user: the root `Short_notebook_1/2.ipynb` still hold E0147 / E0212, `Report.ipynb` is the old report, and the `innlevering` branch is not updated. The new report is `Report_v2.ipynb` (`python tools/build_report_v2.py`). It has to be named `Report.ipynb` or `Report.pdf` in the hand-in.

All models and scores: `experiments/MODELS_AND_SCORES.md`.

**Status of the text below: FINAL as of 2026-10-30, kept as history.** Run stopped 2026-10-30 ~00:15 CET by the stop rule of AGENT_GOAL section 2: M3 reached, two diverse
verified valid candidates (E0147, E0151), and 26 consecutive experiments without a dev gain after E0147 (E0148, E0152-E0176).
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
1 Nov: the root notebooks were rewritten for readability by `tools/build_short_notebooks.py` (only the code the two
members use; same arithmetic, constraint order, feature order, parameters and seeds; features built once instead of
once per member). On 40 cases (30 train over all years + 10 test) the new code gives bit-identical tensors, LP margins,
193-column feature matrix and predictions for all four model paths (LightGBM, XGBoost, both two-stage variants). Full-size
re-verification on IDUN: Short_notebook_2 passed (job 25858089, 87.9 min, peak 16.5 GB, max abs diff 1e-6 to the
submission, the same as the old notebook); Short_notebook_1 passed (job 25858088, 100.4 min, peak 15.4 GB, Spearman 0.99999999,
max abs diff 0.0022, the same as the old notebook). Both verify_Short_notebook_*.json files now belong to the rewritten notebooks. Command once on VPN: `bash tools/idun/sync.sh push`, copy the two
notebooks to the IDUN repo, then `sbatch --cpus-per-task=4 --mem=32G -J vfy1 tools/idun/job.sbatch python
tools/verify_notebook.py E0147 --notebook Short_notebook_1.ipynb` (and E0151 / Short_notebook_2).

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
After E0147 (all noise or dropped on dev, compared plain vs plain against E0147's plain 0.98843): MILP schedule on top
of the LP margin (E0148), LP shadow values of 6 key reservoirs (lpsys, E0152-E0154), all four LP-margin members of
both candidates (E0155), LP with unit states fixed to the MILP schedule (lpmf, E0156/E0157), head-loss scaled
thresholds (hl, E0158/E0159/E0162), lr 0.025 (E0160), 255 leaves (E0161), dropping the hand-made mixed-threshold
groups (E0163/E0164), cross-unit LP power fractions (lpmx, E0165/E0166), LP re-solved at 0.9x / 1.1x end water values
(lpmw, E0167/E0168), the sequence NN with LP margin channels (E0169 0.976, +0.0058 on the NN line) as a third blend
member (E0170), a plant commitment DP in start order (pdp, E0175/E0176).

## 6. Open ideas
- Single-unit commitment DP with real start / stop costs on the LP margin (ucdp): E0171 (E0140 + ucdp) is a valid member
  gain (+0.00038 vs E0140), but the blends E0173 (E0171 + E0172, plain 0.98864) and E0174 (E0171 + E0141, 0.98862) gain
  +0.0002 over E0147 only in 2020 and miss the noise rule. A third seed set or a ucdp variant for the level model may
  turn this into a real gain; its holdout was not looked at (the rule allows that only after a dev pass).
- Weakest units on dev (E0147 OOF): Haukeli 0.960-0.967 every year, Vinje_G3 0.937 in 2020, Vinje_G2, Hogga, Kjela 2019,
  Lio 2021.
- The remaining error is mainly the weekly ON level per unit (oracle: true weekly count + model timing = 0.9936).
  Haukeli alone costs 0.008 AUC in 2020 (its intake-outlet water value order flips after 2019).
- LP dispatch features (E0083) did not help. The two-stage level model (E0087) helps only 2020 alone and in a blend;
  variants (init score E0092, price-rank coupling E0093, XGBoost stage 2 E0089) add nothing.

## 7. All attempts
Output of `python tools/registry_table.py` (from `experiments/registry.csv`) at the end of the run.

| exp_id | parent_id | model_family | change | cv_2019 | cv_2020 | cv_2021 | cv_mean | seed_std | holdout_2022 | public_lb | uses_future_volume | status | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0001 |  | lgbm | baseline (base feature group, 18 features, no within-week volume) | 0.92874 | 0.90929 | 0.90962 | 0.91588 | 0.00075 | 0.93338 | 0.95059 | false | kept | reference baseline |
| E0002 |  | prior | reference model, no inputs except unit and hour | 0.62169 | 0.59782 | 0.55858 | 0.59270 |  |  |  | false | reference | reference floor |
| E0003 |  | unit_logit | reference model, per-unit logistic regression (standardised on training rows), 5 features | 0.92042 | 0.87759 | 0.89535 | 0.89779 | 0.00001 |  |  | false | reference | reference, logistic regression |
| E0004 | E0001 | lgbm | add feature group wv_all (27 features) | 0.98421 | 0.95480 | 0.97704 | 0.97202 | 0.00078 | 0.98313 |  | false | kept | round-1 winner, +0.0561 over E0001, all 3 folds |
| E0005 | E0001 | lgbm | screen only (2021 fold, seed 0), 107 features |  |  | 0.98066 |  |  |  |  | false | screen | not a one-change experiment; used to order round 1 |
| E0006 | E0001 | lgbm | add feature group econ (29 features) | 0.96589 | 0.94320 | 0.95580 | 0.95496 | 0.00161 |  |  | false | dropped | round 1: +0.0391 alone; carried into round 2 as candidate group |
| E0007 | E0001 | lgbm | add feature group vol_all (15 features) | 0.93469 | 0.92278 | 0.92284 | 0.92677 | 0.00041 |  |  | false | dropped | round 1: +0.0109 alone; candidate group for round 2 |
| E0008 | E0001 | lgbm | add feature group inflow_all (18 features) | 0.93195 | 0.90969 | 0.91317 | 0.91827 | 0.00234 |  |  | false | dropped | round 1: +0.0024 < 2x seed std 0.0047, not significant |
| E0009 | E0001 | lgbm | add feature group constraints (14 features) | 0.93631 | 0.92357 | 0.92565 | 0.92851 | 0.00024 |  |  | false | dropped | round 1: +0.0126 alone; candidate group for round 2 |
| E0010 | E0001 | lgbm | add feature group price_shape (10 features) | 0.93249 | 0.91274 | 0.91243 | 0.91922 | 0.00169 |  |  | false | dropped | round 1: +0.0033 alone; candidate group for round 2 |
| E0011 | E0001 | lgbm | add feature group volume_future (8 features, uses_future_volume) | 0.94215 | 0.92556 | 0.93096 | 0.93289 | 0.00093 |  |  | true | dropped | round 1: +0.0170 alone (uses_future_volume); candidate group for round 2 |
| E0012 | E0004 | lgbm | add feature group econ to E0004 | 0.98502 | 0.96609 | 0.97892 | 0.97668 | 0.00029 | 0.98480 | 0.98767 | false | candidate | round-2 winner, +0.0047 all folds |
| E0013 | E0004 | lgbm | add feature group volume_future to E0004 | 0.98437 | 0.95760 | 0.97882 | 0.97360 | 0.00080 |  |  | true | dropped | round 2: +0.0016 vs E0004, smaller than E0012 |
| E0014 | E0004 | lgbm | add feature group constraints to E0004 | 0.98427 | 0.95722 | 0.98130 | 0.97426 | 0.00025 |  |  | false | dropped | round 2: +0.0022 vs E0004, smaller than E0012 |
| E0015 | E0004 | lgbm | add feature group vol_all to E0004 | 0.98517 | 0.95746 | 0.97748 | 0.97337 | 0.00033 |  |  | false | dropped | round 2: +0.0014 vs E0004, smaller than E0012 |
| E0016 | E0004 | lgbm | add feature group price_shape to E0004 | 0.98473 | 0.95579 | 0.97892 | 0.97315 | 0.00052 |  |  | false | dropped | round 2: +0.0011 vs E0004, smaller than E0012 |
| E0017 | E0004 | lgbm | add feature group inflow_all to E0004 | 0.98462 | 0.95580 | 0.97889 | 0.97311 | 0.00094 |  |  | false | dropped | round 2: +0.0011 vs E0004, smaller than E0012 |
| E0018 | E0012 | lgbm | add feature group constraints to E0012 | 0.98513 | 0.96840 | 0.98219 | 0.97857 | 0.00055 | 0.98570 | 0.98822 | false | candidate | round-3 winner, holdout 0.98570; notebook verify running |
| E0019 | E0012 | lgbm | add feature group volume_future to E0012 | 0.98566 | 0.96838 | 0.98004 | 0.97803 | 0.00064 |  |  | true | dropped | round 3: +0.0014 vs E0012, smaller than E0018 |
| E0020 | E0012 | lgbm | add feature group vol_all to E0012 | 0.98609 | 0.96874 | 0.97880 | 0.97788 | 0.00070 |  |  | false | dropped | round 3: +0.0012 vs E0012, smaller than E0018 |
| E0021 | E0012 | lgbm | add feature group price_shape to E0012 | 0.98499 | 0.96692 | 0.98010 | 0.97734 | 0.00026 |  |  | false | dropped | round 3: +0.0007 vs E0012, smaller than E0018 |
| E0022 | E0012 | lgbm | add feature group inflow_all to E0012 | 0.98561 | 0.96795 | 0.98016 | 0.97791 | 0.00020 |  |  | false | dropped | round 3: +0.0012 vs E0012, smaller than E0018 |
| E0023 | E0018 | lgbm | add feature group volume_future to E0018 | 0.98557 | 0.97006 | 0.98325 | 0.97962 | 0.00049 |  |  | true | dropped | round 4: +0.00105 < 0.0011 threshold (uses_future_volume) |
| E0024 | E0018 | lgbm | add feature group inflow_all to E0018 | 0.98547 | 0.96899 | 0.98297 | 0.97915 | 0.00037 |  |  | false | dropped | round 4: +0.0006 |
| E0025 | E0018 | lgbm | add feature group vol_all to E0018 | 0.98558 | 0.96921 | 0.98144 | 0.97874 | 0.00010 |  |  | false | dropped | round 4: +0.0002 |
| E0026 | E0018 | lgbm | add feature group price_shape to E0018 | 0.98556 | 0.96955 | 0.98328 | 0.97946 | 0.00032 |  |  | false | dropped | round 4: +0.0009 < 0.0011 |
| E0027 | E0018 | lgbm | model capacity: lr 0.05, 1200 rounds, 255 leaves (features as E0018) | 0.98566 | 0.97109 | 0.98136 | 0.97937 | 0.00019 |  |  | false | pending |  |
| E0028 | E0018 | stack | two-level stack on top of E0018 (level 1 = E0018 features and model, 1 seed, inner leave-one-year-out with 7 day purge; level 2 = LightGBM on 39 level-1 derived features) | 0.98472 | 0.97253 | 0.98286 | 0.98004 | 0.00006 | 0.98242 |  | false | overfit | stack: dev +0.0015 but holdout 0.98242 < 0.98570 |
| E0029 | E0018 | xgb | model family LightGBM -> XGBoost (hist, lossguide, 127 leaves, eta 0.1, 400 rounds) | 0.98450 | 0.96928 | 0.98241 | 0.97873 | 0.00003 | 0.98494 |  | false | kept | XGBoost, equal to LGBM, for blending |
| E0030 | E0018 | seqnn | model family -> sequence NN (dilated residual 1D CNN + 2-layer BiGRU, 14 x 168 joint output), 117 channels built from the same raw inputs as E0018 plus hourly inflow | 0.97886 | 0.92925 | 0.97086 | 0.95966 | 0.00038 | 0.98025 |  | false | kept | seq NN baseline, 2020 weak |
| E0031 | E0018 | optuna | Optuna study, 32 trials, seed 0 |  |  |  | 0.97992 |  |  |  | false | study | best trial 6 +0.0007 over reference (one seed); stopped for E0054 |
| E0032 | E0030 | seqnn | dropout 0.1 -> 0.3, weight decay 1e-4 -> 1e-3 | 0.97865 | 0.93108 | 0.97083 | 0.96019 | 0.00058 | 0.97996 |  | false | dropped | NN reg, within noise |
| E0033 | E0030 | seqnn | epochs 40 -> 20 | 0.97861 | 0.93521 | 0.97086 | 0.96156 | 0.00187 | 0.98021 |  | false | dropped | NN 20 epochs, within noise |
| E0034 | E0030 | seqnn | width 128 -> 64, GRU hidden 128 -> 64 | 0.97795 | 0.93851 | 0.96651 | 0.96099 | 0.00132 | 0.97961 |  | false | dropped | NN small, within noise |
| E0035 | E0018 | blend | logit blend of E0018 + E0029 + E0030, weights fitted leave-one-fold-out on OOF (final weights on all 3 dev years) | 0.98587 | 0.96907 | 0.98471 | 0.97988 |  | 0.98672 |  | false | dropped | blend with NN v1 below GBDT blend |
| E0036 | E0030 | seqnn | channels_version 1 -> 2 (adds 18 scale-free margin channels) | 0.98042 | 0.94092 | 0.97463 | 0.96533 | 0.00031 | 0.98198 |  | false | kept | NN scale-free margins +0.0057 |
| E0037 | E0018 | blend | logit blend of E0018 + E0029 (LOFO-fitted weights reported next to the plain average) | 0.98548 | 0.97141 | 0.98359 | 0.98016 |  | 0.98575 |  | false | candidate | LGBM+XGB plain logit average, +0.0006 vs E0018 seed-avg (borderline), holdout 0.98575 |
| E0038 | E0018 | lgbm_per_plant | model: one LightGBM per plant (9 models, same params and features) | 0.98380 | 0.96039 | 0.98502 | 0.97640 | 0.00039 | 0.98353 |  | false | dropped | per-plant LightGBM -0.0022 (2020 -0.0080; 2021 +0.0028) |
| E0039 | E0037 | blend | add the NN E0036 as third member to the LightGBM + XGBoost blend E0037 (weights fitted leave-one-fold-out) | 0.98620 | 0.96951 | 0.98500 | 0.98023 |  | 0.98719 |  | false | dropped | no dev gain; holdout +0.0014 |
| E0040 | E0018 | lgbm | add feature group prehist (10 features) | 0.98521 | 0.96886 | 0.98239 | 0.97882 | 0.00058 | 0.98568 |  | false | dropped | prehist +0.00025, below noise threshold 0.0012 |
| E0041 | E0036 | seqnn | drop channels with prefixes p_ash, wve_, m_ (36 channels); keep scale-free margins, ranks, flags | 0.97861 | 0.95803 | 0.96895 | 0.96853 | 0.00030 | 0.97597 |  | false | dropped | dev +0.0032 but only 2020 improves (2019 -0.0018, 2021 -0.0057); holdout 0.97597 < 0.98198: absolute price level matters outside 2020 |
| E0042 | E0018 | lgbm | add feature group mix (4 features: margins over (1-a) wv_in + a wv_out, a = 0.2/0.4/0.6/0.8) | 0.98515 | 0.96530 | 0.98392 | 0.97812 | 0.00013 | 0.98581 |  | false | dropped | mix alone -0.0005 (2020 -0.0031, 2021 +0.0017) |
| E0043 | E0018 | lgbm | add feature groups mix (4) and mix_econ (13) | 0.98514 | 0.96701 | 0.98409 | 0.97875 | 0.00057 | 0.98603 |  | false | dropped | mix + mix_econ +0.0002, noise |
| E0044 | E0036 | seqnn | channels_version 2 -> 3 (adds 32 per-plant mixed-threshold margin channels) | 0.97985 | 0.94793 | 0.97587 | 0.96788 | 0.00170 | 0.98307 |  | false | kept (NN line) | NN mix channels +0.0026, below noise threshold 0.0034 (seed std 0.0017); 2020 +0.007 |
| E0045 | E0018 | lgbm | add feature groups mix (4) and sys (4) | 0.98647 | 0.96652 | 0.98731 | 0.98010 | 0.00049 | 0.98715 |  | false | superseded | mix + sys +0.0015 (passes), superseded by E0046 |
| E0046 | E0018 | lgbm | add feature groups mix (4), mix_econ (13), sys (4), sys_econ (13) | 0.98701 | 0.96814 | 0.98838 | 0.98117 | 0.00051 | 0.98797 | 0.99061 | false | candidate | +0.0026 vs E0018 (threshold 0.0010; 2/3 folds), seed-avg 0.98191, holdout 0.98797; Tokke +0.006-0.008 |
| E0047 | E0018 | lgbm | add feature groups sys (4) and sys_econ (13) only (no mix) | 0.98673 | 0.96834 | 0.98791 | 0.98099 | 0.00042 | 0.98795 |  | false | superseded | sys only 0.98099 = E0046 -0.0002: the mix groups add almost nothing; sys carries the gain |
| E0048 | E0046 | lgbm | add feature group sys_econ_hv (13) | 0.98659 | 0.97089 | 0.98776 | 0.98175 | 0.00033 | 0.98819 |  | false | dropped | sys_econ_hv +0.0006 (threshold 0.00065), only 2020 positive |
| E0049 | E0046 | lgbm | learning_rate 0.1 -> 0.05, num_boost_round 400 -> 900 | 0.98726 | 0.96915 | 0.98878 | 0.98173 | 0.00027 | 0.98813 |  | false | below noise | lr 0.05 / 900 rounds +0.0006 (threshold 0.0010), positive in all 3 folds |
| E0050 | E0029 | xgb | features: E0018 groups -> E0046 groups (+ mix, mix_econ, sys, sys_econ) | 0.98596 | 0.97078 | 0.98710 | 0.98128 | 0.00018 | 0.98758 |  | false | candidate (diverse) | XGBoost on E0046 features: +0.0026 vs E0029 (seed std 0.00018), holdout 0.98758; equal to LightGBM E0046 |
| E0051 | E0046 | lgbm | add feature group sys_hogga (14) | 0.98671 | 0.96924 | 0.98778 | 0.98125 | 0.00058 | 0.98814 |  | false | dropped | sys_hogga +0.0001, noise |
| E0052 | E0046 | lgbm_linthr | model.type lgbm -> lgbm_linthr (adds fold-fitted features linthr_m, linthr_z) | 0.98641 | 0.95225 | 0.97925 | 0.97264 | 0.00077 |  |  | false | dropped | fold-fitted linear thresholds -0.0085 (2020 -0.016): learned threshold does not transfer across price regimes |
| E0053 | E0044 | seqnn | channels_version 3 -> 4 (adds 10 system-threshold channels) | 0.98191 | 0.95275 | 0.97539 | 0.97002 | 0.00151 | 0.98299 |  | false | kept (NN line) | NN sys channels +0.0021 vs E0044, below threshold 0.0030 (seed std 0.0015); holdout 0.98299 |
| E0054 | E0046 | optuna | Optuna study, 40 trials, seed 0 |  |  |  | 0.98240 |  |  |  | false | study | best trial (seed 0) 0.98240 vs reference 0.98108: lr 0.037, 152 leaves, min_data 120, ff 0.72, bf 0.70, l2 12.6, min_gain 0.41, 1071 rounds |
| E0055 | E0046 | lgbm | LightGBM params from E0031 trial 6 (lr 0.081, 493 rounds, 171 leaves, min_data 853, ff 0.966, bf 0.841, l2 0.041, min_gain 0.0056) | 0.98732 | 0.96841 | 0.98842 | 0.98139 | 0.00037 | 0.98798 |  | false | dropped | E0031 best params on E0046 features +0.0002, noise |
| E0056 | E0046 | blend | plain logit average of E0046 + E0050 (LOFO-fitted weights reported next to it) | 0.98717 | 0.96969 | 0.98876 | 0.98187 |  | 0.98817 |  | false | borderline | plain LGBM+XGB avg 0.98258 vs E0046 seed-avg 0.98191 (+0.0007 < 0.0010; only 2020 +0.0025), holdout 0.98817 |
| E0057 | E0046 | lgbm | monotone_increasing on own-threshold margins: price, p_minus_wve, p_div_wve, p_minus_wvs, p_minus_wve_out, in/out/mix60/sys m_z and roll*, mix*_m, sys_tv*/sys_hv50_m (method intermediate) | 0.98634 | 0.96700 | 0.98644 | 0.97993 | 0.00019 | 0.98786 |  | false | dropped | monotone margin constraints -0.0012 (all folds negative) |
| E0058 | E0046 | lgbm | add feature group volume_future (8, uses_future_volume=true) | 0.98741 | 0.97068 | 0.98795 | 0.98201 | 0.00027 | 0.98827 |  | true | below noise | volume_future (flagged) +0.0008, 2021 negative |
| E0059 | E0046 | lgbm | add feature group wkdist (20: margin quantiles 10-90 % over the week for in/out/mix60/sys thresholds) | 0.98691 | 0.96862 | 0.98790 | 0.98114 | 0.00021 | 0.98794 |  | false | dropped | weekly margin quantiles: -0.00003, noise |
| E0060 | E0046 | lgbm | add sys_econ_hv (13) + learning_rate 0.05, 900 rounds | 0.98718 | 0.97048 | 0.98835 | 0.98200 | 0.00033 | 0.98811 |  | false | below noise | Haukeli econ + lr 0.05: +0.0008 vs E0046 (paired seeds; threshold 0.0010 from 6-seed std 0.00049); holdout computed by the old default, not used |
| E0061 | E0060 | lgbm | add feature group volume_future (8, uses_future_volume=true) | 0.98748 | 0.97089 | 0.98817 | 0.98218 | 0.00014 | 0.98828 |  | true | below noise | +volume_future on E0060: +0.0002, noise; holdout computed by the old default, not used |
| E0062 | E0046 | lgbm | train_exclude_years [2015, 2016] (all fits; validation unchanged) | 0.98685 | 0.96451 | 0.98402 | 0.97846 | 0.00043 |  |  | false | dropped | no 2015-2016 in training: -0.0027 (2020 -0.0036, 2021 -0.0044) |
| E0063 | E0046 | lgbm | identical to E0046, seeds [3, 4, 5]; no holdout, no full fit | 0.98656 | 0.97037 | 0.98796 | 0.98163 | 0.00042 |  |  | false | measurement | E0046 with seeds 3-5: 0.98163; 6-seed E0046 mean 0.98140, seed std 0.00049 (2020 fold std 0.0016) |
| E0064 | E0046 | lgbm | add feature group budget (3: budget_hours, budget_ratio, budget_minus_above); unit q_max from the turbine curves | 0.98675 | 0.96816 | 0.98837 | 0.98109 | 0.00043 |  |  | false | dropped | water budget hours: -0.0001; Vesle Kjela +0.002, Haukeli -0.003 |
| E0065 | E0046 | blend | plain logit average of E0060 + E0050 (LOFO-fitted weights reported next to it) | 0.98722 | 0.97155 | 0.98865 | 0.98247 |  |  |  | false | below noise | plain LGBM(E0060)+XGB(E0050) 0.98274 vs E0046 seed-avg 0.98191; only 2020 positive (+0.0032), within 2020 seed noise (two 3-seed groups of E0046 differ by 0.0022) |
| E0066 | E0046 | lgbm | add feature group vol_all (15) | 0.98799 | 0.97014 | 0.98815 | 0.98209 | 0.00036 |  |  | false | below noise | vol_all on E0046 +0.0009 (threshold 0.00098), 2/3 folds |
| E0067 | E0046 | lgbm | add feature group inflow_all (18) | 0.98767 | 0.96964 | 0.98772 | 0.98168 | 0.00048 |  |  | false | below noise | inflow_all on E0046 +0.0005 |
| E0068 | E0046 | lgbm | add feature group price_shape (10) | 0.98720 | 0.96902 | 0.98833 | 0.98151 | 0.00051 |  |  | false | below noise | price_shape on E0046 +0.0003 |
| E0069 | E0046 | lgbm | E0060 (sys_econ_hv, lr 0.05, 900 rounds) + vol_all (15) | 0.98783 | 0.97115 | 0.98806 | 0.98235 | 0.00006 | 0.98851 |  | false | superseded | E0060 + vol_all: +0.0012 vs E0046 (2/3 folds), holdout 0.98851, shuffle 0.485; superseded by E0070 |
| E0070 | E0046 | lgbm | E0069 + inflow_all (18) + price_shape (10) | 0.98837 | 0.97215 | 0.98859 | 0.98304 | 0.00011 | 0.98931 | 0.99135 | false | candidate (submitted) | +0.0019 vs E0046 (3/3 folds), holdout 0.98931, shuffle 0.541, notebook verified 34 min / 13.3 GB, public 0.99135 |
| E0071 | E0046 | catboost | model CatBoost (600 rounds, lr 0.12, depth 8, l2 3, border_count 254, GPU) instead of LightGBM | 0.98482 | 0.96531 | 0.98263 | 0.97759 | 0.00038 |  |  | false | kept (blend member) | CatBoost GPU on E0046 features 0.97759 (-0.0036 vs E0046); logit corr with LightGBM 0.971 (XGB 0.988) |
| E0072 | E0050 | xgb | features: E0046 groups -> E0070 groups (+ sys_econ_hv, vol_all, inflow_all, price_shape) | 0.98718 | 0.97230 | 0.98648 | 0.98199 | 0.00011 | 0.98855 | 0.99126 | false | superseded (verified, submitted) | XGBoost on E0070 features 0.98199, +0.0007 vs E0050 (2/3 folds), holdout 0.98855, shuffle 0.532, notebook verified 16.0 min / 14.4 GB |
| E0073 | E0070 | lgbm | add feature group volume_future (8, uses_future_volume=true) | 0.98849 | 0.97201 | 0.98852 | 0.98301 | 0.00028 |  |  | true | dropped | volume_future on E0070 -0.00003 (uses_future_volume ablation: no value) |
| E0074 | E0070 | lgbm | add feature group prehist (10) | 0.98837 | 0.97110 | 0.98863 | 0.98270 | 0.00021 |  |  | false | dropped | prehist on E0070 -0.0003 |
| E0075 | E0070 | lgbm | add feature group budget (3) | 0.98824 | 0.97093 | 0.98874 | 0.98264 | 0.00009 |  |  | false | dropped | budget on E0070 -0.0004 |
| E0076 | E0070 | lgbm | identical to E0070, seeds [3, 4, 5]; no holdout, no full fit | 0.98842 | 0.97188 | 0.98877 | 0.98302 | 0.00010 |  |  | false | measurement | E0070 seeds 3-5: 0.98302; 6-seed std about 0.0001 -> threshold 0.0002 |
| E0077 | E0070 | blend | plain logit average of E0070 + E0072 (LOFO-fitted weights reported next to it) | 0.98845 | 0.97266 | 0.98852 | 0.98321 |  |  |  | false | below noise | plain E0070+E0072 0.98352 vs E0070 seed-avg 0.98337 (+0.00015 < 0.0002; only 2020 positive) |
| E0078 | E0070 | lgbm | LightGBM params from E0054 trial 29 | 0.98841 | 0.97198 | 0.98856 | 0.98298 | 0.00022 |  |  | false | dropped | E0054 trial 29 params on E0070 features -0.00006 |
| E0079 | E0070 | lgbm | LightGBM params from E0054 trial 35 | 0.98850 | 0.97234 | 0.98872 | 0.98319 | 0.00007 |  |  | false | below noise | E0054 trial 35 params on E0070 features +0.00015 (3/3 folds, threshold 0.0002) |
| E0080 | E0070 | lgbm | LightGBM params from E0054 best: lr 0.0374 / 1071 rounds, 152 leaves, min_data 120, ff 0.715, bf 0.704, l2 12.62, min_gain 0.413 | 0.98856 | 0.97242 | 0.98867 | 0.98322 | 0.00008 |  |  | false | below noise | E0054 best params on E0070 features +0.00018 (3/3 folds, threshold 0.0002) |
| E0081 | E0072 | xgb | eta 0.1 -> 0.05, rounds 400 -> 800 | 0.98729 | 0.97349 | 0.98738 | 0.98272 | 0.00023 | 0.98862 | 0.99123 | false | candidate (diverse, verified) | XGBoost eta 0.05 on E0070 features 0.98272, +0.0007 vs E0072 (3/3 folds), holdout 0.98862, shuffle 0.521; notebook verified IDUN 4 cpu/32 GB 40.0 min 14.4 GB identical |
| E0082 | E0071 | catboost | features: E0046 groups -> E0070 groups | 0.98590 | 0.96859 | 0.98276 | 0.97908 | 0.00075 |  |  | false | dropped | CatBoost on E0070 features 0.97908 (+0.0015 vs E0071, seed std 0.00075); weaker than LightGBM/XGBoost |
| E0083 | E0070 | lgbm | add feature group lp (6: LP Tokke / Vinje output, Vinjevatn level, own plant output, weekly means) | 0.98845 | 0.97241 | 0.98844 | 0.98310 | 0.00018 |  |  | false | dropped | LP cascade dispatch features +0.00006, noise |
| E0084 | E0070 | blend | plain logit average of E0070 + E0072 + E0082 (LOFO-fitted weights reported next to it) | 0.98845 | 0.97266 | 0.98846 | 0.98319 |  |  |  | false | dropped | 3-family plain blend 0.98317 < E0070 seed-avg 0.98337; LOFO weights give CatBoost 0-0.1 |
| E0085 | E0070 | lgbm | learning_rate 0.05 -> 0.025, rounds 900 -> 1800 | 0.98844 | 0.97265 | 0.98884 | 0.98331 | 0.00010 | 0.98931 | 0.99134 | false | candidate (verified) | E0070 at lr 0.025 / 1800 rounds: +0.00027 vs E0070, 3/3 folds; holdout 0.98931 (= E0070); shuffle 0.538; notebook verified IDUN 4 cpu/32 GB 77.3 min 13.3 GB Spearman 0.999999996 |
| E0086 | E0080 | lgbm | learning_rate 0.0374 -> 0.0187, rounds 1071 -> 2142 | 0.98849 | 0.97273 | 0.98883 | 0.98335 | 0.00018 |  |  | false | noise | E0080 params at half lr: 0.98335, +0.00004 vs E0085 (noise) |
| E0087 | E0070 | lgbm_level | E0070 with model type lgbm_level (stage-1 weekly level logit as feature level_z) | 0.98732 | 0.97468 | 0.98801 | 0.98334 | 0.00002 | 0.98855 |  | false | member of E0088 | two-stage weekly level model: +0.0003 mean but only 2020 positive; holdout 0.98855; label shuffle (cell) 0.479 |
| E0088 | E0070 | blend | plain logit average of E0070 + E0087 (LOFO-fitted weights reported next to it) | 0.98821 | 0.97405 | 0.98914 | 0.98380 |  | 0.98941 | 0.99193 | false | superseded (verified, submitted) | plain avg E0070+E0087: dev 0.98419 (+0.0008 vs E0070 seed-avg, 2/3 folds, gain mostly 2020), holdout 0.98941; E0087 shuffle 0.479; notebook verified IDUN 4 cpu/32 GB 67.7 min 18.4 GB Spearman 0.9999999 |
| E0089 | E0081 | lgbm_level | E0081 with model type lgbm_level, level_base xgb (stage-1 weekly level logit as feature level_z) | 0.98620 | 0.97350 | 0.98679 | 0.98216 | 0.00016 |  |  | false | dropped | level model with XGBoost stage 2: 0.98216, -0.0006 vs E0081 (2020 unchanged); the level feature helps only LightGBM |
| E0090 | E0088 | blend | plain logit average of E0085 + E0087 | 0.98819 | 0.97420 | 0.98917 | 0.98386 |  | 0.98940 |  | false | noise vs E0088 | plain avg E0085+E0087 0.98422 vs E0088 0.98419 (+0.00003, noise); vs E0085 seed-avg 0.98347 +0.00075 (2019 -0.0003, 2020 +0.0023, 2021 +0.0002) |
| E0091 | E0088 | blend | plain logit average of E0070 + E0087 + E0081 | 0.98817 | 0.97405 | 0.98906 | 0.98376 |  |  |  | false | noise | plain avg E0070+E0087+E0081: 0.98416 vs E0088 0.98419 (-0.00003); XGBoost adds nothing to the level blend |
| E0092 | E0087 | lgbm_level | E0087 with level_offset true (stage-1 logit as init score, feature kept) | 0.98734 | 0.97477 | 0.98811 | 0.98340 | 0.00014 |  |  | false | noise | level logit as init score: 0.98340 vs E0087 0.98334 (+0.00006); same pattern (2020 up, 2019/2021 down vs E0070) |
| E0093 | E0087 | lgbm_level | E0087 with level_rank true (feature level_rank_m = price rank in week - (1 - stage-1 ON fraction)) | 0.98726 | 0.97479 | 0.98788 | 0.98331 | 0.00007 |  |  | false | noise | level x price-rank feature: 0.98331 vs E0087 0.98334; same pattern |
| E0094 | E0087 | lgbm_level | E0087 with level_folds 10 | 0.98743 | 0.97533 | 0.98757 | 0.98344 | 0.00017 |  |  | false | noise | level model with 10 inner blocks: 0.98344 vs E0087 0.98334 (+0.0001; 2019 +0.0001, 2020 +0.0007, 2021 -0.0004) |
| E0095 | E0087 | lgbm_level | E0087 with level_rounds 1500, level lr 0.02, 63 leaves | 0.98732 | 0.97503 | 0.98819 | 0.98351 | 0.00008 |  |  | false | noise | stronger stage 1 (1500 rounds, lr 0.02, 63 leaves): 0.98351 vs E0087 0.98334 (+0.00017, below 0.0002) |
| E0096 | E0087 | lgbm_level | E0087 with lr 0.025 / 1800 rounds | 0.98752 | 0.97502 | 0.98808 | 0.98354 | 0.00008 |  |  | false | member only | level model at lr 0.025 / 1800: 0.98354 vs E0087 (+0.0002, 3/3 folds, at threshold); blend E0097 shows no gain |
| E0097 | E0088 | blend | plain logit average of E0085 + E0096 | 0.98824 | 0.97418 | 0.98909 | 0.98384 |  |  |  | false | noise | plain avg E0085 + E0096: 0.98421 vs E0088 0.98419 (+0.00002) |
| E0098 | E0070 | lgbm | E0070 + spill (3 per-unit + 12 per-reservoir features) | 0.98868 | 0.97156 | 0.98881 | 0.98302 | 0.00029 |  |  | false | noise | E0070 + spill: 0.98302 vs 0.98304 (2019 +0.0003, 2020 -0.0006, 2021 +0.0002; seed std 0.0003) |
| E0099 | E0087 | lgbm_level | E0087 + spill | 0.98710 | 0.97408 | 0.98819 | 0.98312 | 0.00020 |  |  | false | dropped | level model + spill: 0.98312 vs E0087 0.98334 (-0.0002; 2019 -0.0002, 2020 -0.0006, 2021 +0.0002) |
| E0100 | E0088 | blend | plain logit average of E0098 + E0087 (E0098 replaces E0070) | 0.98836 | 0.97361 | 0.98935 | 0.98378 |  |  |  | false | noise | plain avg E0098 + E0087: 0.98431 vs E0088 0.98419 (+0.00012, below 0.0002; 2019 +0.0002, 2020 -0.0001, 2021 +0.0002) |
| E0101 | E0070 | lgbm | E0070 + inflow_hr (18 hourly inflow / weekly mean features) | 0.98827 | 0.97136 | 0.98826 | 0.98263 | 0.00070 |  |  | false | dropped | E0070 + inflow_hr: 0.98263 vs 0.98304 (-0.0004; seed std 0.0007, 2020 seed 1 0.9692) |
| E0102 | E0070 | lgbm | E0070 with extra_trees true | 0.98832 | 0.97114 | 0.98845 | 0.98264 | 0.00014 |  |  | false | dropped | extra_trees: 0.98264 vs E0070 0.98304 (-0.0004; 2019 -0.0000, 2020 -0.0010, 2021 -0.0001) |
| E0103 | E0070 | lgbm | E0070 with min_data_in_leaf 500 -> 2000, lambda_l2 1 -> 10 | 0.98846 | 0.97304 | 0.98886 | 0.98345 | 0.00012 | 0.98951 | 0.99131 | false | candidate (verified) | E0070 with min_data_in_leaf 2000, lambda_l2 10: 0.98345, +0.0004 vs E0070 (3/3 folds), seed std 0.00012; holdout 0.98951; label shuffle 0.536; notebook verified IDUN 4 cpu/32 GB 40.2 min 13.3 GB Spearman 0.999999995 |
| E0104 | E0070 | lgbm | E0070 with num_leaves 127 -> 63, rounds 900 -> 1800 | 0.98831 | 0.97167 | 0.98796 | 0.98265 | 0.00011 |  |  | false | dropped | 63 leaves / 1800 rounds: 0.98265 vs E0070 0.98304 (-0.0004) |
| E0105 | E0088 | blend | plain logit average of E0103 + E0087 (E0103 replaces E0070) | 0.98831 | 0.97436 | 0.98931 | 0.98399 |  |  |  | false | noise | plain avg E0103 + E0087: 0.98433 vs E0088 0.98419 (+0.00014, below 0.0002) |
| E0106 | E0087 | lgbm_level | E0087 with min_data_in_leaf 2000, lambda_l2 10 | 0.98740 | 0.97480 | 0.98843 | 0.98354 | 0.00006 | 0.98867 |  | false | member of E0108 | E0087 with E0103 regularisation: 0.98354, +0.0002 vs E0087 (3/3 folds); holdout 0.98867; label shuffle 0.466 |
| E0107 | E0103 | lgbm | E0103 with lr 0.025 / 1800 rounds | 0.98853 | 0.97287 | 0.98897 | 0.98346 | 0.00010 |  |  | false | noise | E0103 at lr 0.025 / 1800: 0.98346 vs E0103 0.98345 |
| E0108 | E0088 | blend | plain logit average of E0103 + E0106 | 0.98827 | 0.97459 | 0.98946 | 0.98411 |  | 0.98954 | 0.99182 | false | best candidate (verified) | plain avg E0103 + E0106: dev 0.98440 vs E0088 0.98419 (+0.00021, 3/3 folds); holdout 0.98954 (E0088 0.98941); label shuffle E0103 0.536, E0106 0.466; notebook verified IDUN 4 cpu/32 GB 92.5 min 18.4 GB Spearman 0.99999999 |
| E0109 | E0081 | xgb | E0081 with min_child_weight 50 -> 200, lambda 1 -> 10 | 0.98755 | 0.97332 | 0.98773 | 0.98287 | 0.00004 |  |  | false | noise | XGB min_child_weight 200, lambda 10: 0.98287 vs E0081 0.98272 (+0.00015 < 0.00046 = 2 x E0081 seed std; 2019 +0.0003, 2020 -0.0002, 2021 +0.0004); seed std 0.00004 |
| E0110 | E0103 | lgbm | E0103 with min_data_in_leaf 2000 -> 5000, lambda_l2 10 -> 30 | 0.98849 | 0.97350 | 0.98893 | 0.98364 | 0.00021 |  |  | false | noise | E0103 with min_data_in_leaf 5000, lambda_l2 30: 0.98364 vs E0103 0.98345 (+0.00019 < 0.00024 = 2 x E0103 seed std; 2019 +0.00003, 2020 +0.0005, 2021 +0.00007); seed std 0.0002 |
| E0111 | E0103 | lgbm | E0103 with feature_fraction 0.8 -> 0.5 | 0.98822 | 0.97235 | 0.98777 | 0.98278 | 0.00032 |  |  | false | dropped | E0103 with feature_fraction 0.5: 0.98278 vs E0103 0.98345 (-0.0007), seed std 0.0003 |
| E0112 | E0108 | blend | plain logit average of E0110 + E0106 (E0110 replaces E0103) | 0.98835 | 0.97495 | 0.98949 | 0.98426 |  |  |  | false | noise | plain avg E0110 + E0106: 0.98448 vs E0108 0.98440 (+0.00008) |
| E0113 | E0103 | lgbm | E0103 with bagging_fraction 0.7 -> 0.5 | 0.98835 | 0.97233 | 0.98878 | 0.98315 | 0.00024 |  |  | false | dropped | E0103 with bagging_fraction 0.5: 0.98315 vs E0103 0.98345 (-0.0003) |
| E0114 | E0103 | lgbm | identical to E0103, seeds [3, 4, 5] | 0.98841 | 0.97277 | 0.98872 | 0.98330 | 0.00021 |  |  | false | measurement | E0103 seeds 3-5: 0.98330 (seeds 0-2 0.98345); 6-seed per-seed std about 0.00015 |
| E0115 | E0103 | lgbm | E0103 with features.drop of the 15 raw level features (price, p_mean_wk, p_std_wk, wve_in, wvs_in, wve_out, wve_<9 groups>) | 0.98774 | 0.96664 | 0.98826 | 0.98088 | 0.00000 |  |  | false | dropped | E0103 without 15 raw level features: 0.98088 (-0.0026; 2020 0.96664 vs 0.97304): raw levels are needed (low-price 2020) |
| E0116 | E0103 | blend | plain logit average of E0103 + E0114 (= 6-seed E0103) | 0.98862 | 0.97347 | 0.98913 | 0.98374 |  |  |  | false | noise | 6-seed E0103 (E0103 + E0114 plain avg): 0.98372 vs 3-seed E0103 seed-avg OOF 0.98373; more seeds add nothing |
| E0117 | E0108 | blend | plain logit average of E0103 + E0106 + E0081 | 0.98826 | 0.97459 | 0.98940 | 0.98408 |  |  |  | false | noise | plain avg E0103 + E0106 + E0081: 0.98430 vs E0108 0.98440 (-0.0001); XGBoost adds nothing to the blend |
| E0118 | E0103 | lgbm | E0103 + lp_hk (8 features of the LP with Haukeli) | 0.98851 | 0.97290 | 0.98898 | 0.98346 | 0.00020 |  |  | false | noise | E0103 + LP with Haukeli: 0.98346 vs E0103 0.98345 (2019 +0.0000, 2020 -0.0001, 2021 +0.0001) |
| E0119 | E0106 | lgbm_level | E0106 with level_quantiles true (stage 1 on weekly mean, q25 and q75 of every feature) | 0.98746 | 0.97436 | 0.98800 | 0.98327 | 0.00013 |  |  | false | dropped | level model stage 1 with weekly q25/q75: 0.98327 vs E0106 0.98354 (-0.0003) |
| E0120 | E0103 | lgbm | E0103 with recency_weight 2.0 (row weight 1 + 2 x case index / 2922: 2015 weight 1, 2022 weight 3) | 0.98837 | 0.97224 | 0.98845 | 0.98302 | 0.00036 |  |  | false | dropped | recency weight 2.0: 0.98302 vs E0103 0.98345 (-0.0004; 2019 -0.0001, 2020 -0.0008, 2021 -0.0004); holdout not looked at (did not pass) |
| E0121 | E0103 | lgbm | E0103 with max_bin 255 -> 1023 | 0.98832 | 0.97188 | 0.98833 | 0.98285 | 0.00014 |  |  | false | dropped | max_bin 1023: 0.98285 vs E0103 0.98345 (-0.0006) |
| E0122 | E0103 | lgbm | E0103 with path_smooth 0 -> 10 | 0.98839 | 0.97160 | 0.98874 | 0.98291 | 0.00011 |  |  | false | dropped | path_smooth 10: 0.98291 vs E0103 0.98345 (-0.0005, mostly 2020) |
| E0123 | E0108 | postproc | post-processing of E0108 OOF: HMM posterior mixed with the raw prediction in logit space, alpha chosen leave-one-year-out (tools: experiments/E0123_hmm108/hmm_eval.py) | 0.98814 | 0.97459 | 0.98910 | 0.98394 |  |  |  | false | dropped | HMM smoothing of E0108 OOF: LOFO alpha gives 0.98394 vs 0.98411 (same weighted OOF, -0.00016); helps 2020 (+0.0008 at alpha 0.2), hurts 2019/2021 |
| E0124 | E0103 | lgbm_per_plant | model type lgbm -> lgbm_per_plant (E0103 features and params) | 0.98818 | 0.96913 | 0.99056 | 0.98262 | 0.00011 |  |  | false | member only | per-plant LightGBM on E0103 config: 0.98262 (2019 0.98818, 2020 0.96913, 2021 0.99056): better within-unit ranking in 2021, much worse 2020 |
| E0125 | E0108 | blend | plain logit average of E0070 + E0087 + E0103 + E0106 | 0.98832 | 0.97451 | 0.98940 | 0.98408 |  |  |  | false | noise | plain avg E0070 + E0087 + E0103 + E0106: 0.98433 vs E0108 0.98440 (-0.00007); the less regularised members add nothing |
| E0126 | E0103 | blend | plain logit average of E0103 + E0124 | 0.98889 | 0.97237 | 0.98968 | 0.98365 |  |  |  | false | noise | plain avg E0103 + E0124: 0.98389 vs E0103 seed-avg OOF 0.98373 (+0.00016 < 0.00024; 2019 +0.0002, 2020 -0.0013, 2021 +0.0016) |
| E0127 | E0108 | blend | plain logit average of E0103 + E0106 + E0124 | 0.98857 | 0.97318 | 0.98997 | 0.98391 |  |  |  | false | noise (borderline) | plain avg E0103 + E0106 + E0124: 0.98464 vs E0108 0.98440 (+0.000238, threshold 0.00024 = 2 x largest member seed std; 2019 +0.0005, 2020 -0.0010, 2021 +0.0012); not taken: just below threshold and loses in the hardest year |
| E0128 | E0124 | lgbm_per_plant | identical to E0124, seeds [3, 4, 5] | 0.98820 | 0.96846 | 0.99062 | 0.98243 | 0.00027 |  |  | false | measurement | per-plant seeds 3-5: 0.98243 (E0124 seeds 0-2 0.98262) |
| E0129 | E0124 | lgbm_per_plant | equal logit average of E0124 (seeds 0-2) and E0128 (seeds 3-5) | 0.98831 | 0.96907 | 0.99074 | 0.98271 |  |  |  | false | member only | 6-seed per-plant (E0124 + E0128 logit average): 0.98271 (2019 0.98831, 2020 0.96907, 2021 0.99074) |
| E0130 | E0108 | blend | plain logit average of E0103 + E0106 + E0129 (6-seed per-plant) | 0.98858 | 0.97305 | 0.98997 | 0.98387 |  |  |  | false | noise | plain avg E0103 + E0106 + E0129: 0.98461 vs E0108 0.98440 (+0.000215 < 0.00024; 2019 +0.0005, 2020 -0.0011, 2021 +0.0012); confirms E0127 is below threshold |
| E0131 | E0106 | lgbm_level | E0106 with level_day true (extra column level_zd) | 0.98723 | 0.97510 | 0.98779 | 0.98337 | 0.00003 |  |  | false | dropped | daily stage-1 level: 0.98337 vs E0106 0.98354 (2019 0.98723, 2020 0.97510, 2021 0.98779) |
| E0132 | E0106 | lgbm_level | E0106 with level_cross true (14 columns level_u0..13 = stage-1 logits of all units in the case) | 0.98754 | 0.97657 | 0.98856 | 0.98422 | 0.00015 | 0.98897 |  | false | member of E0133 | +0.00068 vs E0106 (2019 +0.0001, 2020 +0.0018, 2021 +0.0001), seed std 0.00015, holdout 0.98897 (E0106 0.98867), shuffle 0.494 |
| E0133 | E0108 | blend | plain logit average of E0103 + E0132 (E0132 replaces E0106) | 0.98824 | 0.97532 | 0.98942 | 0.98433 |  | 0.98964 | 0.99196 | false | best candidate (verified) | plain 0.98476 vs E0108 0.98440: +0.00036, 3/3 folds; holdout 0.98964 (E0108 0.98954); shuffle E0103 0.536 / E0132 0.494; notebook verified 71.7 min, 18.9 GB |
| E0134 | E0089 | lgbm_level | E0089 with level_cross true | 0.98633 | 0.97501 | 0.98663 | 0.98265 | 0.00012 | 0.98767 |  | false | member of E0135 | XGB level + level_cross: 0.98265 vs E0089 0.98216; holdout 0.98767; shuffle 0.483 |
| E0135 | E0081 | blend | plain logit average of E0081 + E0134 | 0.98732 | 0.97504 | 0.98803 | 0.98346 |  | 0.98877 |  | false | candidate #2 (verified) | plain 0.98365 vs E0081 seed-avg +0.00066 (2/3 folds); holdout 0.98877 (E0081 0.98862); shuffle E0081 0.521 / E0134 0.483; notebook verified 74.7 min, 18.6 GB |
| E0136 | E0133 | blend | plain logit average of E0103 + E0132 + E0134 | 0.98824 | 0.97532 | 0.98942 | 0.98433 |  |  |  | false | dropped | plain 0.98459 vs E0133 0.98476 (-0.00017; 2019 -0.0004, 2020 +0.0004, 2021 -0.0005) |
| E0137 | E0132 | lgbm_level | E0132 with min_data_in_leaf 2000 -> 5000, lambda_l2 10 -> 30 | 0.98755 | 0.97651 | 0.98879 | 0.98428 | 0.00004 |  |  | false | noise | E0132 with min_data 5000 / lambda_l2 30: 0.98428 vs 0.98422 (+0.00006) |
| E0138 | E0103 | lgbm | E0103 + milp (5 features from the MILP schedule) | 0.98887 | 0.98074 | 0.98863 | 0.98608 | 0.00007 | 0.98912 |  | false | member of E0144 (overfit) | E0103 + milp: dev +0.0026 (2020 +0.0077); holdout 0.98912 vs E0103 0.98951 (Haukeli -0.013, Lio -0.0065); shuffle 0.528 |
| E0139 | E0132 | lgbm_level | E0132 + milp (5 features from the MILP schedule) | 0.98858 | 0.98378 | 0.98853 | 0.98696 | 0.00003 | 0.98873 |  | false | member of E0144 (overfit) | E0132 + milp: dev +0.0027 (2020 +0.0072); holdout 0.98873 vs E0132 0.98897 (Haukeli -0.021); shuffle 0.465 |
| E0140 | E0103 | lgbm | E0103 + lpm (16 features from the LP effective margin) | 0.99015 | 0.98251 | 0.98956 | 0.98741 | 0.00013 | 0.98961 |  | false | member of E0147 | E0103 + lpm: 0.98741 (+0.0040, 3/3); holdout 0.98961 (E0103 0.98951); shuffle 0.544 |
| E0141 | E0132 | lgbm_level | E0132 + lpm (16 features from the LP effective margin) | 0.98970 | 0.98506 | 0.98965 | 0.98814 | 0.00012 | 0.98934 |  | false | member of E0147 | E0132 + lpm: 0.98814 (+0.0039, 3/3); holdout 0.98934 (E0132 0.98897); shuffle 0.477 |
| E0142 | E0138 | lgbm | E0138 + lpm (milp and lpm together) | 0.99024 | 0.98302 | 0.98997 | 0.98775 | 0.00030 | 0.98952 |  | false | member of E0148 | E0138 + lpm: 0.98775; holdout 0.98952; shuffle 0.545 |
| E0143 | E0139 | lgbm_level | E0139 + lpm (milp and lpm together) | 0.98982 | 0.98526 | 0.98940 | 0.98816 | 0.00002 | 0.98920 |  | false | member of E0148 | E0139 + lpm: 0.98816; holdout 0.98920; shuffle 0.471 |
| E0144 | E0133 | blend | plain logit average of E0138 + E0139 | 0.98901 | 0.98306 | 0.98917 | 0.98708 |  | 0.98928 |  | false | overfit | dev 0.98733 (+0.0026 vs E0133) but holdout 0.98928 < E0133 0.98964 (-0.00036). Loss is Haukeli: dev diff 2019 +0.009, 2020 +0.03, 2021 -0.003 (E0138); MILP Haukeli economics fit the old regime only |
| E0145 | E0081 | xgb | E0081 + milp (5 MILP schedule features) | 0.98814 | 0.98111 | 0.98742 | 0.98556 | 0.00007 |  |  | false | pending |  |
| E0146 | E0134 | lgbm_level | E0134 + milp (5 MILP schedule features) | 0.98756 | 0.98413 | 0.98657 | 0.98609 | 0.00006 |  |  | false | member only | E0134 + milp: 0.98609 vs E0134 0.98265 (+0.0034) |
| E0147 | E0133 | blend | plain logit average of E0140 + E0141 (LP margin members) | 0.99001 | 0.98463 | 0.99014 | 0.98826 |  | 0.98979 | 0.99278 | false | best candidate (verified) | plain 0.98843 vs E0133 0.98476 (+0.0037, 3/3); holdout 0.98979 (E0133 0.98964); shuffle 0.544 / 0.477; notebook verified 93.7 min, 20.7 GB |
| E0148 | E0133 | blend | plain logit average of E0142 + E0143 (milp + LP margin members) | 0.99020 | 0.98449 | 0.99007 | 0.98825 |  | 0.98967 |  | false | noise vs E0147 | plain 0.98858 vs E0147 0.98843 (+0.00015); holdout 0.98967 |
| E0149 | E0081 | xgb | E0081 + lpm (16 LP effective margin features) | 0.98983 | 0.98341 | 0.98933 | 0.98753 | 0.00004 | 0.98927 |  | false | member of E0151 | E0081 + lpm: 0.98753 (+0.0048); holdout 0.98927 (E0081 0.98862); shuffle 0.529 |
| E0150 | E0134 | lgbm_level | E0134 + lpm (16 LP effective margin features) | 0.98907 | 0.98494 | 0.98900 | 0.98767 | 0.00010 | 0.98869 |  | false | member of E0151 | E0134 + lpm: 0.98767 (+0.0050); holdout 0.98869 (E0134 0.98767); shuffle 0.487 |
| E0151 | E0135 | blend | plain logit average of E0149 (E0081 + lpm) + E0150 (E0134 + lpm) | 0.98971 | 0.98497 | 0.98990 | 0.98819 |  | 0.98938 | 0.99243 | false | candidate #2 (verified) | plain 0.98835 vs E0135 0.98365 (+0.0047, 3/3); holdout 0.98938 (E0135 0.98877); shuffle 0.529 / 0.487; notebook verified 85.5 min, 21.9 GB |
| E0152 | E0140 | lgbm | E0140 + lpsys (12 features, hourly and weekly mean shadow values of 6 reservoirs) | 0.99025 | 0.98258 | 0.99011 | 0.98765 | 0.00004 |  |  | false | noise | E0140 + lpsys: 0.98765 vs 0.98741 (+0.00024 < 2 x 0.00013) |
| E0153 | E0141 | lgbm_level | E0141 + lpsys (12 features, hourly and weekly mean shadow values of 6 reservoirs) | 0.98978 | 0.98547 | 0.98966 | 0.98830 | 0.00011 |  |  | false | noise | E0141 + lpsys: 0.98830 vs 0.98814 (+0.00016) |
| E0154 | E0147 | blend | plain logit average of E0152 + E0153 | 0.99013 | 0.98427 | 0.99019 | 0.98820 |  |  |  | false | noise | plain 0.98863 vs E0147 0.98843 (+0.00019 < 0.0002) |
| E0155 | E0147 | blend | plain logit average of E0140 + E0141 + E0149 + E0150 | 0.99000 | 0.98478 | 0.99020 | 0.98833 |  |  |  | false | noise | plain 0.98856 vs E0147 0.98843 (+0.00012; 2019 -0.0001, 2020 +0.0005, 2021 -0.0000) |
| E0156 | E0140 | lgbm | E0140 + lpmf (14 features from the LP margin with unit states fixed to the MILP schedule) | 0.99023 | 0.98211 | 0.99004 | 0.98746 | 0.00016 |  |  | false | noise | E0140 + lpmf: 0.98746 vs 0.98741 |
| E0157 | E0141 | lgbm_level | E0141 + lpmf (14 features from the LP margin with unit states fixed to the MILP schedule) | 0.98975 | 0.98507 | 0.98952 | 0.98811 | 0.00008 |  |  | false | noise | E0141 + lpmf: 0.98811 vs 0.98814 |
| E0158 | E0140 | lgbm | E0140 + hl (15 features, head-loss scaled LP and system margins) | 0.99023 | 0.98215 | 0.98994 | 0.98744 | 0.00004 |  |  | false | noise | E0140 + hl: 0.98744 vs 0.98741 (2019 +0.0001, 2020 -0.0004, 2021 +0.0004) |
| E0159 | E0141 | lgbm_level | E0141 + hl (15 features, head-loss scaled LP and system margins) | 0.98997 | 0.98518 | 0.98992 | 0.98836 | 0.00002 |  |  | false | noise | E0141 + hl: 0.98836 vs 0.98814 (+0.00022 < 2 x 0.00012; 3/3 small) |
| E0160 | E0141 | lgbm_level | E0141 with learning_rate 0.05 -> 0.025, rounds 900 -> 1800 | 0.98980 | 0.98507 | 0.98953 | 0.98813 | 0.00004 |  |  | false | noise | E0141 at lr 0.025 / 1800 rounds: 0.98813 vs 0.98814 |
| E0161 | E0140 | lgbm | E0140 with num_leaves 127 -> 255 | 0.99012 | 0.98197 | 0.98965 | 0.98725 | 0.00012 |  |  | false | dropped | E0140 with 255 leaves: 0.98725 vs 0.98741 (2020 -0.0005) |
| E0162 | E0147 | blend | plain logit average of E0158 + E0159 | 0.99021 | 0.98441 | 0.99034 | 0.98832 |  |  |  | false | noise | plain 0.98854 vs E0147 0.98843 (+0.00011; 2020 -0.0002) |
| E0163 | E0140 | lgbm | E0140 without the groups mix_econ and sys_econ_hv (-26 features) | 0.99020 | 0.98205 | 0.99014 | 0.98746 | 0.00027 |  |  | false | noise | E0140 without mix_econ + sys_econ_hv: 0.98746 vs 0.98741 (+0.00005 < 2 x seed std) |
| E0164 | E0141 | lgbm_level | E0141 without the groups mix_econ and sys_econ_hv (-26 features) | 0.98991 | 0.98489 | 0.98966 | 0.98815 | 0.00008 |  |  | false | noise | E0141 without mix_econ + sys_econ_hv: 0.98815 vs 0.98814 |
| E0165 | E0140 | lgbm | E0140 + lpmx (16 features, LP power fraction of all 14 units at the hour, plant sibling mean, margin rank in plant) | 0.99025 | 0.98236 | 0.98993 | 0.98751 | 0.00029 |  |  | false | noise | E0140 + lpmx: 0.98751 vs 0.98741 (+0.0001 < 2 x seed std) |
| E0166 | E0141 | lgbm_level | E0141 + lpmx (16 features, LP power fraction of all 14 units at the hour, plant sibling mean, margin rank in plant) | 0.98979 | 0.98490 | 0.98911 | 0.98793 | 0.00009 |  |  | false | dropped | E0141 + lpmx: 0.98793 vs 0.98814 (2021 -0.0005) |
| E0167 | E0140 | lgbm | E0140 + lpmw (4 features, LP margins at 0.9x / 1.1x end water values, re-routing residual, count of positive margins) | 0.99035 | 0.98191 | 0.98948 | 0.98725 | 0.00011 |  |  | false | dropped | E0140 + lpmw: 0.98725 vs 0.98741 (2020 -0.0002, 2021 -0.0005) |
| E0168 | E0141 | lgbm_level | E0141 + lpmw (4 features, LP margins at 0.9x / 1.1x end water values, re-routing residual, count of positive margins) | 0.98995 | 0.98524 | 0.98916 | 0.98812 | 0.00002 |  |  | false | noise | E0141 + lpmw: 0.98812 vs 0.98814 |
| E0169 | E0053 | seqnn | E0053 with channels_version 4 -> 5 (42 channels: per-unit LP effective margin asinh / scale-free and LP power fraction) | 0.98367 | 0.96408 | 0.97958 | 0.97578 | 0.00087 |  |  | false | member only | seq NN + LP margin channels 0.97578 vs E0053 0.97002 (+0.0058, 3/3; NN line); 2020 0.964 still far below trees |
| E0170 | E0147 | blend | weighted logit blend of E0140 + E0141 + E0169 (weights fitted leave-one-fold-out) | 0.99012 | 0.98446 | 0.99025 | 0.98827 |  |  |  | false | noise | LOFO weighted 0.98827 vs E0147 0.98826 (NN weight 0.05-0.1; 2020 +0.0004, 2019/2021 ~0); plain 0.98743 |
| E0171 | E0140 | lgbm | E0140 + ucdp (6 features, single-unit commitment DP max-marginals on the LP margin at 1x / 3x start costs and on the intake water value margin) | 0.99007 | 0.98339 | 0.98992 | 0.98779 | 0.00017 |  |  | false | member only | E0140 + ucdp: 0.98779 vs 0.98741 (+0.00038 > 2 x 0.00013; 2019 -0.0001, 2020 +0.0009, 2021 +0.0004) |
| E0172 | E0141 | lgbm_level | E0141 + ucdp (6 features, single-unit commitment DP max-marginals on the LP margin at 1x / 3x start costs and on the intake water value margin) | 0.98968 | 0.98566 | 0.98941 | 0.98825 | 0.00006 |  |  | false | noise | E0141 + ucdp: 0.98825 vs 0.98814 (+0.00011; 2020 +0.0006, 2021 -0.0002) |
| E0173 | E0147 | blend | plain logit average of E0171 + E0172 (E0140 / E0141 + ucdp) | 0.99005 | 0.98489 | 0.99005 | 0.98833 |  |  |  | false | noise | plain 0.98864 vs E0147 plain 0.98843 (+0.00020 < 0.00026; 2019 -0.00006, 2020 +0.00067, 2021 0.0): only 2020 gains |
| E0174 | E0147 | blend | plain logit average of E0171 (E0140 + ucdp) + E0141 | 0.99012 | 0.98501 | 0.99036 | 0.98850 |  |  |  | false | noise | plain 0.98862 vs E0147 plain 0.98843 (+0.00019 < 0.0002; 2019 -0.00002, 2020 +0.0004, 2021 +0.0002) |
| E0175 | E0171 | lgbm | E0171 + pdp (2 features, plant commitment DP max-marginal over the start cost and its sign) | 0.99007 | 0.98360 | 0.98986 | 0.98784 | 0.00009 |  |  | false | noise | E0171 + pdp: 0.98784 vs 0.98779 |
| E0176 | E0172 | lgbm_level | E0172 + pdp (2 features, plant commitment DP max-marginal over the start cost and its sign) | 0.98975 | 0.98492 | 0.98951 | 0.98806 | 0.00014 |  |  | false | dropped | E0172 + pdp: 0.98806 vs 0.98825 (2020 -0.0007) |
