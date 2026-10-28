# E0109 xgb81_reg

**Hypothesis.** The stronger leaf regularisation that helped LightGBM in all folds (E0103, mostly 2020) also helps XGBoost. for XGBoost.

**Change vs parent (E0081).** E0081 with min_child_weight 50 -> 200, lambda 1 -> 10

**Result.** dev CV 0.98287 (2019 0.98755 / 2020 0.97332 / 2021 0.98773), seed std 0.00004. Gain vs parent +0.00015 (per fold 2019 +0.00026, 2020 -0.00017, 2021 +0.00035); noise threshold 0.00046.
Runtime 30.4 min on IDUN idun-05-15 | 16 cpus | job 25816253; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.980, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.952, Haukeli_G1 0.934, Songa_G1 0.996, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Noise vs E0081 (+0.00015, threshold 0.00046). Unlike LightGBM, 2020 does not improve.
