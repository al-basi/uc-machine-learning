# E0084 blend3_lgb_xgb_cat

**Hypothesis.** Three tree families on the same E0070 features (LightGBM E0070, XGBoost E0072, CatBoost E0082; CatBoost is the least correlated) average out more model-specific error than the two-family blend E0077.

**Change vs parent (E0070).** plain logit average of E0070 + E0072 + E0082 (LOFO-fitted weights reported next to it)

**Result.** dev CV 0.98319 (2019 0.98845 / 2020 0.97266 / 2021 0.98846). Gain vs parent +0.00015 (per fold 2019 +0.00008, 2020 +0.00051, 2021 -0.00013); noise threshold 0.00023.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.926, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.989

**Status.** Dropped: plain average of LightGBM, XGBoost and CatBoost 0.98317 is below E0070's seed-averaged OOF 0.98337; LOFO-fitted weights give CatBoost 0 to 0.1. A third family does not help.
