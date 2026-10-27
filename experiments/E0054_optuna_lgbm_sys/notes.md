# E0054 optuna_lgbm_sys

**Hypothesis.** The optimum of E0031 may shift with the 34 new threshold features of E0046; repeat the search there.

**Setup.** As E0031 (TPE, MedianPruner, objective mean dev AUC seed 0, rounds = 40 / lr), sampler seed 1, E0046
features, first trials = hand-set reference and E0031's best. 40 trials (26 complete, 14 pruned), 6 h on 16 CPUs.

**Result.** Reference 0.98108; best 0.98240 (+0.0013, one seed): lr 0.037 (1071 rounds), 152 leaves, min_data_in_leaf
120, feature_fraction 0.72, bagging 0.70, lambda_l2 12.6, min_gain_to_split 0.41. The best region prefers small leaves
with a large split gain threshold and strong L2, plus a low learning rate. The lr part was taken up in E0049/E0070;
trial 29 on the E0070 features (E0078) gave -0.00006, trial 35 (E0079) and the final best (E0080) are tested.

**Status.** Study only.
