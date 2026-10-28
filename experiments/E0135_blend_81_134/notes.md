# E0135 blend_81_134

**Hypothesis.** The XGBoost level model with cross-unit levels (E0134) adds the weekly level to the XGBoost candidate, as E0087 did for LightGBM; their average is a stronger diverse candidate

**Change vs parent (E0081).** plain logit average of E0081 + E0134

**Result.** dev CV 0.98346 (2019 0.98732 / 2020 0.97504 / 2021 0.98803). Gain vs parent +0.00074 (per fold 2019 +0.00003, 2020 +0.00155, 2021 +0.00065); noise threshold 0.00046.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.980, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.952, Haukeli_G1 0.938, Songa_G1 0.996, Kjela_G1 0.982, Vesle Kjela_G1 0.986

**Status.** XGBoost family blend E0081 + E0134: +0.00066 over E0081, candidate #2 replacement if holdout and notebook pass.
