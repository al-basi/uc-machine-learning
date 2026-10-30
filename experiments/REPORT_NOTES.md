# REPORT NOTES (running, grouped by report section)

Numbers here come from scripts in this repo; re-run before quoting in the report.

## 1. Exploratory data analysis

### Domain knowledge
- Labels are unit commitment decisions from SINTEF's SHOP optimiser (v17.17.0) for the Tokke-Vinje system:
  17 reservoirs, 9 plants, 14 units, one-week cases (168 h) started every day 2015-2024.
- SHOP maximises market income minus the value of water used, with the end-of-week water value as the price
  of stored water. A unit is expected ON when the price exceeds the water value of the water it uses
  (plus start/stop costs and reservoir/flow limits).
- Topology (from `Tokke_Vinje_topology.yaml`), intake -> plant -> outlet:
  Bandak -> Hogga -> sea; Vinjevatn -> Tokke -> Bandak; Byrtevatn -> Lio -> river r_Vest_Vassdraget -> Bandak;
  Botnedalsvatn -> Byrte -> Byrtevatn; Vaamarvatn (fed from Totak by tunnel) -> Vinje -> Vinjevatn;
  Vatjern -> Haukeli -> Vinjevatn; Songavatn + Bitdalsvatn (tunnels) -> Songa -> Totak;
  Foersvatn -> Kjela -> Hyljelihyl; Kjelavatn -> Vesle Kjela -> Foersvatn.

### How the data was generated / intuitive checks
- Volume is realised (historical) storage, not SHOP's planned trajectory: the daily storage change plus
  inflow of an intake reservoir correlates only 0.0 to 0.28 with its plant's daily ON fraction.
- Water values are given in EUR/MWh and behave as plant-level thresholds: price minus intake end water value
  has single-feature AUC 0.89-0.99 for most units; converting with energy equivalents (cumulative head)
  makes it much worse (0.52-0.90).
- Water value series come in 9 identical groups: Kjelavatn=Staavatn; Langesae=Foersvatn=Bordalsvatn;
  Venemo=Vaamarvatn=Totak=Hyljelihyl; Bitdalsvatn=Songavatn; Langeidvatn=Vatjern; Botnedalsvatn; Vinjevatn;
  Bandak; Byrtevatn. These match the hydraulic sub-systems.
- Price is hourly until 2025-09-30 22:00 UTC, then quarter-hourly; resampled to hourly mean.
  No missing values in price, volume, water value or labels.

### Single features
- Target: ON rate 0.516; per unit from 0.26 (Vinje_G3) to 0.75 (Lio_G1); per year 0.34 (2022) to 0.63 (2018).
- Single-feature AUC of price minus intake end water value per unit: Byrte 0.989, Vesle Kjela 0.985,
  Songa 0.972, Kjela 0.955, Hogga/Tokke/Lio ~0.90, Haukeli 0.853, Vinje 0.76-0.78. Raw price alone 0.39-0.56.
- Water value at the start of the week is much weaker than at the end (e.g. Tokke 0.61 vs 0.90).

### Pairs and groups of features
- Unit x reservoir AUC matrix (price minus each group's water value): Vinje follows its outlet Vinjevatn
  (0.88) more than its intake (0.76). Tokke units follow Vinjevatn (0.90). Lio follows Byrtevatn (0.90).
- Tokke unit patterns (G1 G2 G3 G4): 1111 46.0 %, 0000 32.8 %, 1000 10.4 %, ... => start order G1, G3, G4, G2.
  Vinje: 000 51.4 %, 111 25.9 %, 110 16.1 %, 100 6.6 % => order G1, G2, G3. (from the AGENT_GOAL sandbox check)

### Mixed water value thresholds (found 2026-10-27, after the group selection)
- Some units do not follow the water value of one reservoir but a mix of two. Single-feature AUC of
  price - ((1 - a) wv_1 + a wv_2), searched over all pairs of the 9 water value groups and a in {0.2, ..., 0.8}:
  Tokke_G1 0.947 at 0.35 Totak + 0.65 Vinjevatn (intake Vinjevatn alone 0.896); Vinje_G1 0.961 at the same mix
  (0.760 intake, 0.880 outlet); Haukeli 0.887 at 0.65 Vatjern + 0.35 Vinjevatn (0.853). All other units are best with
  their own intake. Repeating the search on 2015-2018 only (inside every fold's training data) gives the same pairs.
- Physical reading: Vinjevatn (9.4 Mm3) is a small buffer between Vinje (from Totak) and Tokke, so water released by
  Vinje must soon pass Tokke too; the system behaves as one cascade valued between the Totak and Vinjevatn water values.

### Cleaning
- Hyljelihyl and Vatjern storage is a constant 50 % placeholder; excluded from storage features.
- `total_calculation_time` exists only for training cases; dropped.

## 2. Feature engineering
Rows are (case, unit, hour): 2,922 training cases x 14 units x 168 h = 6.9 M rows. Features are built from the raw
inputs of the case week only (plus start/end water values from the definition). Groups (src/features.py):
- `base` (18): unit, hour in horizon, hour of day, day of week, day of year, price, intake end/start water value, price
  minus / over end water value, price rank and z-score in the week, weekly price mean/std, intake fill, intake inflow.
- `wv_all` (27): price minus the end water value of each of the 9 water value groups, the levels, start-end trends.
- `econ` (29): margins over the intake and outlet water value: run length and margin sum of consecutive hours above /
  below the threshold, position in the run, start-cost scaled run value (p_max, start cost from the YAML), rolling
  3/7/13/25 h margins, daily mean/max/fraction above.
- `constraints` (14): hourly min flow (6 rivers), min volume (3 reservoirs, as fraction of max), r_Vest_Vassdraget
  min-flow deficit vs its own inflow, start storage headroom above the min volume.
- `vol_all` (15), `inflow_all` (18), `price_shape` (10), `volume_future` (8, uses_future_volume), `prehist` (10).
- `mix` (4): margins over intake/outlet mixes (a = 0.2/0.4/0.6/0.8); `mix_econ` (13): econ features over the a = 0.6 mix;
  `sys` (4): margins over Totak/Vinjevatn mixes (0.5, 0.65, 0.8) and 0.5 Vatjern + 0.5 Vinjevatn; `sys_econ` (13):
  econ features over 0.35 Totak + 0.65 Vinjevatn.
Feature selection = greedy forward selection over groups with full dev CV (3 folds x 3 seeds), one group per round,
all candidates of a round from the same parent (registry E0004-E0026):
| round | parent | winner | gain | other groups (gain) |
|---|---|---|---|---|
| 1 | E0001 0.91588 | wv_all (E0004) 0.97202 | +0.0561 | econ +0.0391, volume_future +0.0170, constraints +0.0126, vol_all +0.0109, price_shape +0.0033, inflow_all +0.0024 (noise) |
| 2 | E0004 | econ (E0012) 0.97668 | +0.0047 | constraints +0.0022, volume_future +0.0016, vol_all +0.0014, price_shape +0.0011, inflow_all +0.0011 |
| 3 | E0012 | constraints (E0018) 0.97857 | +0.0019 | volume_future +0.0014, inflow_all +0.0012, vol_all +0.0012, price_shape +0.0007 |
| 4 | E0018 | none passes the noise threshold 0.0011 | | volume_future +0.00105, price_shape +0.0009, inflow_all +0.0006, vol_all +0.0002 |
After the group rounds (from E0018): mix alone -0.0005 (E0042), mix + mix_econ +0.0002 (E0043), mix + sys +0.0015
(E0045), mix + mix_econ + sys + sys_econ +0.0026 (E0046, holdout 0.98797; Tokke units gain +0.006 to +0.008 OOF AUC).
Round 5 on E0046 (one group each): vol_all +0.0009, inflow_all +0.0005, price_shape +0.0003, volume_future +0.0008,
Haukeli system econ +0.0006, lr 0.05 / 900 rounds +0.0006, all below the threshold 0.00098 (E0046 6-seed std 0.00049).
Combined (E0069: Haukeli econ + lr 0.05 + vol_all) +0.0012, (E0070: + inflow_all + price_shape) +0.0019 with all three
folds positive and holdout 0.98931: individually unprovable small gains added up. Dropped families: fold-fitted linear
thresholds (E0052), monotone constraints (E0057, -0.0012), weekly margin quantiles (E0059), water budget hours (E0064),
leaving 2015-2016 out of training (E0062, -0.0027).
Rejected physics hypotheses (EDA section): energy-equivalent conversion of water values; realised storage as SHOP's
trajectory (the within-week volume group is only the 3rd-5th group and never passes in later rounds).

### The step that mattered most: an optimisation model of the whole system as a feature generator (29 Oct)
- Idea: SHOP solves an optimisation problem; the per-row margins (price - one water value) only approximate it. We
  wrote our own simplified version of that problem (src/shop_milp.py) and use its solution as features.
- Model: per case one linear program over 168 h with all 17 reservoirs (balances, min / max volume), rivers, tunnels,
  9 plants, 14 units (p_min / p_max, start / stop costs), min-flow and min-volume constraints (soft), inflows of the
  week. Objective: income from the price minus, for each MWh, the end water value of the plant's intake reservoir
  ("production" valuation; valuing stored water with energy equivalents matched SHOP much worse, threshold AUC on
  2015-2018 e.g. Byrte 0.891 vs 0.984).
- MILP (binary unit states) vs LP relaxation: the MILP schedule itself (group `milp`, 5 features) gave +0.0026 dev but
  lowered the 2022 holdout (Haukeli), so it was recorded as overfit (E0144). The LP relaxation is the useful part:
  the duals (shadow prices) of the reservoir balances say what one more m3 of water is worth in each reservoir and
  hour. Effective margin of a unit: lpm_m = price - intake water value - (shadow(intake) - shadow(outlet)) per MWh.
  It is the threshold SHOP "sees" when the network binds (Vinjevatn full or empty, spill, min flow).
- Group `lpm` (16): lpm_m, the LP power fraction, the shadow part alone, and the econ block (runs, rolling and daily
  statistics) over lpm_m. Pooled single-feature train AUC: lpm_m 0.895 vs price - intake water value 0.868.
- Gain: E0103 + lpm = E0140 +0.0040, E0132 + lpm = E0141 +0.0039, positive in all 3 years, largest in 2020 (the low
  price year where the network constraints bind most). Holdout up, label shuffle 0.54 / 0.48.
- 2,922 + 725 cases solve in about 2 min on 16 cores (HiGHS via scipy), so the notebooks compute it from the raw
  data (no precomputed file).
- Variants that did not add anything on top (all noise): shadow values of 6 key reservoirs (lpsys), LP with unit
  states fixed to the MILP schedule (lpmf), head-loss scaled thresholds per unit (hl), cross-unit LP power fractions
  (lpmx), LP re-solved at 0.9x / 1.1x water values (lpmw), plant commitment DP in start order (pdp). A single-unit
  commitment DP with real start / stop costs on lpm_m (ucdp) helped the plain LightGBM member (+0.0004, E0171) but
  the blend gain (+0.0002, only 2020) stayed below the noise rule.

## 3. Models (at least two predictor types)
- Unit x hour prior (E0002, 0.593), per-unit logistic regression (E0003, 0.898), LightGBM (E0001 0.916 -> E0018 0.979),
  XGBoost on the E0018 features (E0029, 0.979, equal), LightGBM per plant (E0038), two-level stack (E0028, overfit on
  holdout), sequence NN: dilated residual 1D CNN + BiGRU over 168 h with joint 14 x 168 output (E0030 0.960, with
  scale-free margin channels E0036 0.965; much weaker in 2020, the low-price year).
- Seed averaging (3 seeds) adds about +0.001 AUC per fold for LightGBM: the model has high variance at lr 0.1.
- Two-stage "level" model (E0087 -> E0106 -> E0132, model type lgbm_level): the oracle analysis showed the error is the
  weekly ON level, not the timing. Stage 1 predicts each unit's weekly ON fraction from weekly aggregates (fitted
  out-of-fold inside the training data); stage 2 is the hourly LightGBM with the stage-1 logit as a feature. E0132
  (level_cross) gives stage 2 the stage-1 logits of all 14 units, so each unit sees how much the rest of the system is
  expected to run: +0.0007 vs E0106, mostly 2020.
- XGBoost (lossguide, same features): E0072 / E0081, a little below LightGBM; with the level model and lpm it is the
  second candidate family (E0149 / E0150 -> E0151).
- CatBoost (E0071 / E0082 0.979): weaker, gets weight 0-0.1 in blends. Per-plant LightGBM (E0124): weaker alone.
- Sequence NN line: E0053 0.970 -> with per-unit LP margin channels E0169 0.976; still weak in 2020 (0.964) and adds
  nothing in a blend (E0170).
- Best model per family (dev CV): logistic regression 0.898, NN 0.976, CatBoost 0.979, LightGBM + lpm 0.987 (E0140),
  XGBoost level model + lpm 0.988 (E0150), LightGBM level model + lpm 0.988 (E0141); blends E0147 0.9884 / E0151
  0.9884 (plain average).

## 4. Hyperparameter search
- E0031: Optuna TPE + MedianPruner on the dev folds (objective mean dev AUC, seed 0, E0018 features), SQLite storage.
  32 trials (15 complete, 17 pruned). Reference 0.97920, best 0.97992 (+0.0007): higher feature_fraction (~0.95),
  bagging ~0.84, min_data_in_leaf ~850, small L2, 120-300 leaves, lr 0.04-0.08. Parameters matter much less than
  features (one feature group was worth +0.0026, E0046).
- E0054: same search on the E0046 features; its best parameters on the E0070 features (E0078-E0080) gave at most
  +0.00018, below the noise rule, so the hand-set parameters stayed.
- Single changes with full dev CV that did pass: lr 0.1 -> 0.05 with 900 rounds (E0049), min_data_in_leaf 500 -> 2000
  and lambda_l2 1 -> 10 (E0103, +0.0004 in all years). Tried and dropped: lr 0.025 (E0085 / E0107 / E0160: equal),
  63 / 255 leaves (E0104 / E0161), feature_fraction 0.5, bagging 0.5, max_bin 1023, path_smooth 10, extra_trees,
  min_data 5000 (E0110 / E0137), recency weights (E0120).
- Final LightGBM parameters (E0140 / E0141): lr 0.05, 900 rounds, 127 leaves, min_data_in_leaf 2000, feature_fraction
  0.8, bagging 0.7 every iteration, lambda_l2 10, max_bin 255, 3 seeds. XGBoost (E0149 / E0150): eta 0.05, 800 rounds,
  lossguide with 127 leaves, min_child_weight 50, subsample 0.7, colsample 0.8.

## 5. Model interpretation
(tools/interpret.py E0046: LightGBM trained on the 2021 fold's training rows, SHAP = LightGBM pred_contrib on 300k
validation rows of 2021; outputs in experiments/E0046_lgbm_mix_sys_econ/interpret/)
- SHAP share by feature group: base 34 %, econ 24 %, sys_econ 15 %, wv_all 12 %, sys 4 %, mix_econ 4 %, mix 4 %,
  constraints 2 %. Top features: unit_id, in_run_value (margin sum of the current run over the intake threshold x
  p_max / start cost), sys_run_value (same over the Totak-Vinjevatn threshold), mix20_m, p_div_wve, p_z_wk.
  Start-cost economics of contiguous runs above the threshold dominate; Tokke and Vinje units use sys_run_value as
  their 2nd-3rd feature, the plants far from the Tokke-Vinje cascade (Byrte, Vesle Kjela) use their own intake.
- Final model E0070 (experiments/E0070_lgbm_combo_all/interpret/): SHAP shares base 32 %, econ 23 %, sys_econ 14 %,
  wv_all 8 %, sys 4 %, mix 4 %, mix_econ 4 %, price_shape 3.5 %, sys_econ_hv 2 %, vol_all 2 %, inflow_all 1.7 %,
  constraints 1.5 %. The groups added last carry little SHAP mass each but together gave +0.0019 dev AUC.
- Single-feature PDPs are flat (pdp.png): the margins are redundant, moving one alone changes little. A price-shift
  curve (price_shift.png: constant added to all hourly prices, all features rebuilt) shows a smooth increasing
  response for every unit; Vesle Kjela commits first, Kjela last, Tokke G1 > G3 > G4 > G2 and Vinje G1 > G2 > G3
  reproduce the start order seen in the labels.
- Oracle decomposition (E0046 OOF): with the true weekly ON count per unit and the model's hour ranking AUC would be
  0.9936; with the model's weekly level and perfect timing 0.9603. The remaining error is mainly the weekly level.

- Final model E0140 (LightGBM + lpm), tools/interpret.py E0140 --year 2021 (experiments/E0140_lgbm103_lpm/interpret/):
  SHAP share per group lpm 32 %, base 23 %, sys_econ 11 %, wv_all 8 %, econ 8 %, the rest 1-3 % each. Top features:
  unit_id, lpm_pf, lpm_shadow, lpm_run_value, sys_run_value, lpm_m_z, p_z_wk, lpm_m (7 of the top 10 from lpm). Per
  unit, Vinje G1-G3 and Haukeli rank lpm_shadow (the network part of the margin) first, all other units lpm_pf: the
  units the plain water value could not explain in the EDA are the ones using the network information. The
  single-feature PDP of lpm_m is flat (P(ON) range 0.003-0.023, about 15 redundant margin features); the price-shift
  what-if (all features rebuilt) is monotone from -35 EUR/MWh up and reproduces the start order (Tokke G1 > G3 > G4 > G2,
  Vinje G1 > G2 > G3 at +40).

## 6. Ensembling and final selection
- Seed averaging: 3 seeds per model (about +0.001 AUC per fold at lr 0.1; at lr 0.05 the seeds agree closely, 6-seed
  std 0.0001 for E0070).
- Logit blends with leave-one-fold-out simplex weights next to a plain average (tools/blend.py): E0037 (E0018+XGB),
  E0039 (+NN), E0056 (E0046+XGB), E0065 (E0060+XGB), E0077 (E0070+XGB). LOFO-fitted weights were never better than
  the plain average; blends gain only in 2020 (the low-price year) and lose slightly in 2019/2021, never above the
  noise threshold. Stacking (E0028) overfit (holdout down). So the final picks are single-family models.
- History of the best candidate: E0070 (0.9834) -> E0088 (+ level model, 0.9842) -> E0108 (0.9844) -> E0133
  (+ level_cross, 0.9848) -> E0147 (+ LP margin in both members, 0.9884).
- What finally worked in blending: two members that differ in structure (plain hourly LightGBM and the two-stage
  level model), each with 3 seeds, averaged in logit space with equal weights. Fitted weights never beat the plain
  average; adding XGBoost, CatBoost, per-plant or NN members never passed the noise rule.
- Final selection (FINAL_REPORT.md, chosen on dev CV and the 2022 holdout, not on public LB):
  #1 E0147 = E0140 (LightGBM + lpm) + E0141 (level model + lpm): dev 0.98843, holdout 0.98979, public 0.99278.
  #2 E0151 = E0149 (XGBoost + lpm) + E0150 (XGBoost level model + lpm): dev 0.98835, holdout 0.98938, public 0.99243.
  The second pick is a different library and tree growth with the same features, as a hedge.

## 7. Validation design
- Leakage audits: label shuffle within year, cell level: E0012 0.508, E0018 0.523 (about 0.5). Case-block level keeps
  the unit/hour structure and yearly ON rates: 0.645 (prior 0.593). A first cross-year shuffle was flawed (it moved
  validation-year labels into training) and was replaced.
- Holdout 2022 tracks dev CV: E0001 0.933, E0004 0.983, E0012 0.985, E0018 0.986; the stack E0028 broke this pattern
  (dev up, holdout down) and was dropped as overfit.
- Purged year folds (dev 2019, 2020, 2021; holdout 2022; 7 day purge) because consecutive cases share 144
  of 168 hours.
- Acceptance rule for every experiment: dev CV gain >= max(0.0002, 2 x seed std) over 3 seeds and positive in >= 2 of
  3 years; then the 2022 holdout must not drop (else "overfit": E0028 stack, E0144 MILP blend); then a label-shuffle
  run must give about 0.5 (E0140 0.544, E0141 0.477, E0149 0.529, E0150 0.487); then the notebook must reproduce the
  submission offline on 4 CPU / 32 GB (E0147 103 min, peak 20.7 GB; E0151 87 min, 21.9 GB).
- 176 experiments in total; 26 in a row without a dev gain after E0147 ended the search (stop rule).

### Error analysis of E0108 (28 Oct 17:20)
Oracle per unit (replace one unit's OOF predictions by the truth, gain in micro AUC), mean over 2019-2021:
Haukeli_G1 +0.0049 (2020 +0.0089), Vinje_G3 +0.0033, Vinje_G2 +0.0026, Kjela_G1 +0.0024, Hogga_G1 +0.0021,
Tokke_G2 +0.0021. Per unit AUC of Haukeli_G1 0.945 / 0.908 / 0.963 (2019/2020/2021), the weakest unit. Led to E0118
(LP with Haukeli competing with Vinje for Vinjevatn).

### Haukeli regime change (28 Oct 18:30)
Oracle on E0108 OOF: Haukeli's error is the weekly level (fixing the level +0.0056 in 2020, the timing +0.0012); 92 %
of its 2020 weeks are all-on or all-off. Haukeli's ON share falls from 0.87 (2015) to 0.48 (2019), 0.24 (2020) and
0.14 (2022) while the Vatjern minus Vinjevatn end water value goes from -15 (2015) to +4 (2020), +15 (2021) and +127
(2022). Spearman of the Haukeli weekly ON share with the Vatjern inflow: 0.13 (2015-18), 0.45 (2020), 0.56 (2022):
once Vatjern water is worth more than Vinjevatn water, Haukeli runs mainly to pass its inflow (run-of-river like).
A hand-made regime feature (inflow share when Vatjern > Vinjevatn, else hours above the mixed threshold) helped 2020
(0.51 vs 0.25) but hurt 2019/2021, so it was not added; the model has the inputs. Led to E0120 (recency weights).
