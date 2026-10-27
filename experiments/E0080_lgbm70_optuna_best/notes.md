# E0080 lgbm70_optuna_best

**Hypothesis.** E0054's final best (0.98240 vs 0.98108 reference, seed 0, E0046 features): small leaves with a large min_gain_to_split and strong L2 at lr 0.037; a different regularisation than E0070's hand-set parameters.

**Change vs parent (E0070).** LightGBM params from E0054 best: lr 0.0374 / 1071 rounds, 152 leaves, min_data 120, ff 0.715, bf 0.704, l2 12.62, min_gain 0.413

**Result.** dev CV 0.98322 (2019 0.98856 / 2020 0.97242 / 2021 0.98867), seed std 0.00008. Gain vs parent +0.00018 (per fold 2019 +0.00019, 2020 +0.00027, 2021 +0.00008); noise threshold 0.00023.
Runtime 37.7 min on IDUN idun-03-11 | 16 cpus | job 25806456; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.928, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Below noise: +0.00018 vs E0070, positive in all folds, just under 0.0002. With E0079 (+0.00015) this says the Optuna region is at most marginally better than E0070's hand-set parameters at lr 0.05.
