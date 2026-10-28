# E0106 lgbm87_reg

**Hypothesis.** The regularisation that helped E0070 in all folds (E0103) also helps the stage-2 model of the level model.

**Change vs parent (E0087).** E0087 with min_data_in_leaf 2000, lambda_l2 10

**Result.** dev CV 0.98354 (2019 0.98740 / 2020 0.97480 / 2021 0.98843), seed std 0.00006. Gain vs parent +0.00021 (per fold 2019 +0.00008, 2020 +0.00012, 2021 +0.00042); noise threshold 0.00020.
Runtime 28.9 min on IDUN idun-04-01 | 16 cpus | job 25813491; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.983, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.936, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.986

**Status.** Member of E0108: +0.0002 vs E0087, 3/3 folds.
