# PLAN: TDT4173 unit commitment (agent run)

Written 2026-10-27, phase 0. Updated as results come in (see "Log of decisions" at the end).

## 1. Objective and grading arithmetic
- Grade = number of Virtual Teams beaten on the PRIVATE leaderboard (2024 test cases). N = 10 VTs.
- A needs k = 9: beat VT2 (public 0.99022). Beating VT1 (public 0.99040) gives 100 base points.
- Student teams already reach 0.998 public, so >= 0.99 is feasible with the provided data.
- The private set is a different year (2024) than public (2023), so selection is by dev CV and the 2022
  holdout, never by public LB.

## 2. What the data is (from docs and checks)
- Labels are SHOP v17.17.0 unit commitment decisions for 14 units x 168 h per daily rolling case.
  SHOP is a deterministic optimiser, so labels are a function of the case inputs: hourly price, hourly
  inflow, start storage, end-of-horizon water values (start + 7 days), constraints, topology.
- Checked: realised storage (`Historical_volume`) inside the week is NOT SHOP's trajectory:
  daily (storage change + inflow) of an intake reservoir correlates only 0.0 to 0.28 with the daily ON
  fraction of its plant. So the within-week volume idea (AGENT_GOAL 9.2) is expected to give little; it
  is still tested once (E0004) because the goal asks for it, flagged `uses_future_volume`.
- Checked: water values are already plant-level thresholds in EUR/MWh. Price minus the end water value of
  the intake reservoir has single-feature AUC 0.89 to 0.99 for most units; rescaling by energy
  equivalents (cumulative head) makes it much worse (rejected hypothesis).
- Checked: Vinje follows the water value of its OUTLET Vinjevatn (AUC 0.88) more than its intake
  (Vaamarvatn/Totak, 0.76). Vinjevatn is tiny (9.4 Mm3), so Vinje and Tokke are coupled. Water value
  series come in 9 identical groups (Kjelavatn=Staavatn; Langesae=Foersvatn=Bordalsvatn;
  Venemo=Vaamarvatn=Totak=Hyljelihyl; Bitdalsvatn=Songavatn; Langeidvatn=Vatjern; and 4 singletons).
- Baseline error analysis (E0001 screen, 2021): AUC 0.912. Byrte, Songa, Kjela, Vesle Kjela are at
  0.98 to 0.999; Vinje (0.71 to 0.77), Haukeli (0.81), Lio (0.87), Tokke (0.90), Hogga (0.93) are the
  problem. With the true weekly ON fraction per unit and the model's hour ranking, AUC would be 0.972; with
  the model's level and perfect timing 0.957. Both the weekly level and the hourly timing need work, the
  level a bit more.

## 3. Validation (why this CV)
- Purged year folds (`src/folds.py`, identical to `src/split.py`): dev folds 2019, 2020, 2021, each
  holding out a full year with a 7 day purge; locked holdout 2022 (never used for selection, only checked
  for candidates that pass the noise threshold). Reason: consecutive cases share 144 of 168 hours
  (87.8 % agreement), so random KFold leaks; test is later years, so year blocks mimic the shift.
- Selection metric: mean micro AUC over the 3 dev folds, 3 seeds. Noise threshold:
  max(0.0002, 2 x seed std) and positive in >= 2 of 3 folds.
- Preprocessing: LightGBM bins are built on the training rows of each fit only; per-unit logistic models
  standardise on training rows only. No target encoding of any kind.
- Public LB: a third, noisy check, logged in SUBMISSIONS.md.

## 4. Leakage risks found
1. `total_calculation_time` exists only in train: never used (not loaded into features).
2. Labels of neighbouring cases: never used as features (they overlap 144 h).
3. Within-week storage (`VOL[1:]`): provided data covering the test weeks, allowed but flagged
   `uses_future_volume=true` (group `volume_future`).
4. Within-week daily water values (WV at d+1..d+6) are not SHOP inputs; only start (d) and end (d+7)
   values are used, as the data description defines.
5. Data after the case horizon (prices beyond d+7, neighbouring test cases' inputs): not used.
6. Year-identifying features (raw price level, day of year): kept in moderation; adversarial validation
   in phase 2 decides whether to replace them with regime-invariant versions.

## 5. Prioritised experiment list
Expected payoff (H/M/L), cost in minutes of local CPU (3 folds x 3 seeds), how judged.

| # | Idea | Payoff | Cost | Judged by |
|---|---|---|---|---|
| E0001 | LightGBM baseline, 18 base features | ref | 8 | reference |
| E0002/3 | references: unit x hour prior; per-unit logistic on price - water value | ref | 3 | reference, 2nd/3rd predictor type |
| next | all 9 water value groups (price minus each, level, trend) | H | 8 | dev CV |
| next | start storage of all reservoirs, weekly inflow of all | H | 8 | dev CV |
| next | weekly price shape: count/rank of hours above each water value, rolling price stats, daily rank | H | 8 | dev CV |
| next | within-week volume physics (flagged) | L-M | 8 | dev CV + ablation |
| next | constraints (min flow / min volume) | L | 8 | dev CV |
| next | start/stop cost economics: (p - wv) x p_max vs start cost, block value of runs | M | 8 | dev CV |
| next | per-plant models or nested ordering for Tokke/Vinje | M | 20 | dev CV |
| next | XGBoost / CatBoost on the best features, logit blend | M | 30 | dev CV, noise rule |
| next | sequence NN over 168 h (CPU, small) | M | 60+ | dev CV |
| next | Optuna on LightGBM (dev folds, SQLite) | M | 60-120 | dev CV, stability |
| next | HMM/Viterbi style smoothing with min up/down times | L-M | 10 | dev CV |

## 6. Log of decisions
- 2026-10-27: within-week volume physics demoted from "most likely" to low priority after the
  correlation check above; water value groups promoted to the first feature experiment.
- 2026-10-27 09:40: IDUN available. Feature groups are tested by greedy forward selection, one group added per round,
  all candidates of a round run in parallel from the same parent (each is a one-change experiment).
  Round 1 (parent E0001): wv_all +0.056 >> econ +0.039 > volume_future +0.017 > constraints +0.013 > vol_all +0.011.
  Round 2 (E0004): econ +0.0047. Round 3 (E0012): constraints +0.0019. Round 4 (E0018): nothing passes the noise
  threshold (volume_future +0.00105, price_shape +0.0009). Feature selection by groups stops at E0018 (76 features).
- 2026-10-27 10:40: error analysis on E0012/E0018 says hour timing within the week is the larger remaining error
  -> tried a nested two-level stack (E0028): dev +0.0015 but holdout 2022 drops (0.98242 vs 0.98570) -> overfit, dropped.
- 2026-10-27 11:00: seed averaging is worth ~+0.001 per fold (high-variance model). XGBoost (E0029) equals LightGBM;
  logit average +0.0007 on OOF. A sequence NN (E0030, CNN + BiGRU) is weaker alone (0.971 on 2021) but less
  correlated (0.93) and adds +0.0013 in a 0.2-weight blend on 2021. Next: regularise the NN, Optuna for LightGBM
  (E0031, running), then a blend of LightGBM + XGBoost + NN with leave-one-fold-out weights (tools/blend.py).
- 2026-10-27 12:00-13:10: physics search over water value pairs found mixed thresholds (Vinje: 0.4 Vaamarvatn/Totak +
  0.6 Vinjevatn; Tokke: 0.35 Totak + 0.65 Vinjevatn; Haukeli: Vatjern/Vinjevatn), same pairs on 2015-2018 only.
  E0046 (mix + sys groups with econ features) +0.0026, holdout 0.98797, public 0.99061 (above VT1). Ablation E0047: the
  Totak-Vinjevatn system thresholds carry the gain. Dropped: fold-fitted linear thresholds (E0052, does not transfer
  across price regimes), Hogga cascade (E0051), Haukeli econ (E0048, just below noise), per-plant models (E0038),
  previous-day prices (E0040), NN without absolute channels (E0041).
- 2026-10-27 13:10: oracle decomposition of E0046 OOF: true weekly ON count per unit + model timing would give 0.9936,
  model level + perfect timing 0.9603 -> weekly level is the remaining error. No single case-level driver (residual
  correlations <= 0.21). Next: monotone constraints (E0057), volume_future on E0046 (E0058), Optuna on E0046 features
  (E0054), LGBM+XGB blend (E0056 borderline), interpretation (SHAP/PDP) for the report.
