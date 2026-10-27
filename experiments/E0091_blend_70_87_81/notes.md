# E0091 blend_70_87_81

**Hypothesis.** Adding the verified XGBoost candidate E0081 to E0088 averages out library-specific error on top of the level-model gain.

**Change vs parent (E0088).** plain logit average of E0070 + E0087 + E0081

**Result.** dev CV 0.98376 (2019 0.98817 / 2020 0.97405 / 2021 0.98906). Gain vs parent -0.00004 (per fold 2019 -0.00004, 2020 +0.00000, 2021 -0.00008); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.933, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Noise: 0.98416 vs E0088 0.98419.
