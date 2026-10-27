# E0031 optuna_lgbm

**Hypothesis.** The LightGBM parameters of E0001-E0018 are untuned defaults; a TPE search on the dev folds finds a
better, stable setting.

**Setup.** Optuna TPE (seed 0, 10 random start-up trials) + MedianPruner (after each fold, order 2020, 2021, 2019),
objective = mean dev micro AUC, seed 0, E0018 features. Search: learning_rate 0.03-0.15 (log), rounds = 40 / lr,
num_leaves 31-511, min_data_in_leaf 50-5000, feature_fraction 0.4-1, bagging_fraction 0.5-1, lambda_l2 1e-3-30,
min_gain_to_split 1e-4-1. First trial = hand-set reference. SQLite storage on IDUN (experiments/optuna.db).

**Result.** Stopped by the agent after 32 trials (15 complete, 17 pruned, 1 h 20 min on 16 CPUs) to free the
SQLite file for E0054 on the new features. Reference trial 0.97920; best trial 6: 0.97992 (+0.0007, one seed):
lr 0.081 (493 rounds), 171 leaves, min_data_in_leaf 853, feature_fraction 0.966, bagging_fraction 0.841, lambda_l2 0.041,
min_gain 0.0056. The top 6 trials agree: feature_fraction 0.84-0.97, bagging 0.83-0.94, min_data 720-1440, small L2,
120-300 leaves. Gains are small: the features matter far more than the parameters.

**Status.** Study only. Best parameters re-run with 3 seeds on the E0046 features as E0055.
