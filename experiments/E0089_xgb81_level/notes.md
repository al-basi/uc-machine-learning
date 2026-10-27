# E0089 xgb81_level

**Hypothesis.** The stage-1 weekly level feature that helped LightGBM in 2020 (E0087) also helps XGBoost, and gives a second level-model blend member.

**Change vs parent (E0081).** E0081 with model type lgbm_level, level_base xgb (stage-1 weekly level logit as feature level_z)

**Result.** dev CV 0.98216 (2019 0.98620 / 2020 0.97350 / 2021 0.98679), seed std 0.00016. Gain vs parent -0.00056 (per fold 2019 -0.00109, 2020 +0.00001, 2021 -0.00060); noise threshold 0.00046.
Runtime 26.6 min on IDUN idun-04-02 | 16 cpus | job 25806938; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.977, Byrte_G1 0.996, Vinje_G1 0.983, Vinje_G2 0.978, Vinje_G3 0.952, Haukeli_G1 0.934, Songa_G1 0.995, Kjela_G1 0.978, Vesle Kjela_G1 0.985

**Status.** Dropped: 0.98216 vs E0081 0.98272 (-0.0006). 2019 -0.0011, 2020 +0.0000, 2021 -0.0006: unlike LightGBM, XGBoost gains nothing in 2020 from the level feature.
