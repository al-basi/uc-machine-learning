# E0092 lgbm70_level_offset

**Hypothesis.** Using the stage-1 weekly level logit as the starting score (init_score) instead of only a feature makes stage 2 model the hourly deviation from the weekly level, which may keep the 2020 level gain without losing timing in 2019/2021.

**Change vs parent (E0087).** E0087 with level_offset true (stage-1 logit as init score, feature kept)

**Result.** dev CV 0.98340 (2019 0.98734 / 2020 0.97477 / 2021 0.98811), seed std 0.00014. Gain vs parent +0.00007 (per fold 2019 +0.00002, 2020 +0.00009, 2021 +0.00010); noise threshold 0.00027.
Runtime 26.7 min on IDUN idun-04-03 | 16 cpus | job 25807466; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.937, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.985

**Status.** Noise vs E0087 (+0.00006). 2019 0.98734, 2020 0.97477, 2021 0.98811.
