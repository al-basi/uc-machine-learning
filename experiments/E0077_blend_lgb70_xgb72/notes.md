# E0077 blend_lgb70_xgb72

**Hypothesis.** LightGBM E0070 and XGBoost E0072 on the same features make partly different errors; their plain logit average is a lower-variance, more diverse final model than LightGBM alone.

**Change vs parent (E0070).** plain logit average of E0070 + E0072 (LOFO-fitted weights reported next to it)

**Result.** dev CV 0.98321 (2019 0.98845 / 2020 0.97266 / 2021 0.98852). Gain vs parent +0.00017 (per fold 2019 +0.00008, 2020 +0.00051, 2021 -0.00007); noise threshold 0.00023.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.927, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Below noise: plain average 0.98352 vs E0070's seed-averaged OOF 0.98337 (+0.00015, threshold 0.0002); 2019 -0.0002, 2020 +0.0013, 2021 -0.0006. Blending helps only the unusual year 2020.
