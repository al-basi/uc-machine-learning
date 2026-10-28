# E0134 xgb_level_cross

**Hypothesis.** The cross-unit stage-1 levels that lifted the LightGBM level model (E0132, +0.0007) also lift the XGBoost level model, giving a stronger diverse candidate

**Change vs parent (E0089).** E0089 with level_cross true

**Result.** dev CV 0.98265 (2019 0.98633 / 2020 0.97501 / 2021 0.98663), seed std 0.00012. Gain vs parent +0.00049 (per fold 2019 +0.00013, 2020 +0.00151, 2021 -0.00016); noise threshold 0.00031.
Runtime 32.1 min on IDUN idun-03-02 | 16 cpus | job 25823570; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.976, Byrte_G1 0.997, Vinje_G1 0.984, Vinje_G2 0.978, Vinje_G3 0.953, Haukeli_G1 0.939, Songa_G1 0.995, Kjela_G1 0.978, Vesle Kjela_G1 0.986

**Status.** Cross-unit levels also lift the XGBoost level model (+0.0005 over E0089).
