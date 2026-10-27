# E0079 lgbm70_optuna35

**Hypothesis.** Optuna E0054 second best trial 35 (0.98213, seed 0): more leaves (247), min_data 64, strong L2 10.2, min_gain 0.75, ff 0.74, bf 0.79, lr 0.033 / 1221 rounds; a differently regularised optimum.

**Change vs parent (E0070).** LightGBM params from E0054 trial 35

**Result.** dev CV 0.98319 (2019 0.98850 / 2020 0.97234 / 2021 0.98872), seed std 0.00007. Gain vs parent +0.00015 (per fold 2019 +0.00013, 2020 +0.00019, 2021 +0.00013); noise threshold 0.00023.
Runtime 52.2 min on IDUN idun-03-11 | 16 cpus | job 25806304; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.990

**Status.** Below noise: +0.00015 vs E0070, positive in all three folds but under the threshold 0.0002. Strong L2 (10) with min_gain 0.75 and lr 0.033 is as good as E0070's setting, not clearly better.
