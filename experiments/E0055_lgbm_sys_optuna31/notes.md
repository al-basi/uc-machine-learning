# E0055 lgbm_sys_optuna31

**Hypothesis.** The best E0031 parameters (found on the E0018 features: feature_fraction 0.97, bagging 0.84, min_data_in_leaf 853, 171 leaves, lr 0.081, 493 rounds) transfer to the E0046 features.

**Change vs parent (E0046).** LightGBM params from E0031 trial 6 (lr 0.081, 493 rounds, 171 leaves, min_data 853, ff 0.966, bf 0.841, l2 0.041, min_gain 0.0056)

**Result.** dev CV 0.98139 (2019 0.98732 / 2020 0.96841 / 2021 0.98842), seed std 0.00037. Gain vs parent +0.00021 (per fold 2019 +0.00032, 2020 +0.00028, 2021 +0.00004); noise threshold 0.00101.
Holdout 2022: 0.98798.
Runtime 25.0 min on IDUN idun-03-02 | 16 cpus | job 25803421; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.984, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.920, Songa_G1 0.995, Kjela_G1 0.982, Vesle Kjela_G1 0.990

**Status.** Dropped: +0.0002, noise. The E0031 optimum (found on other features) does not transfer measurably.
