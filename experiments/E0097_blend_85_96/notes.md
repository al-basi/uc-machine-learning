# E0097 blend_85_96

**Hypothesis.** Both members at the lower learning rate (E0085, E0096) make the level blend better and more stable than E0088.

**Change vs parent (E0088).** plain logit average of E0085 + E0096

**Result.** dev CV 0.98384 (2019 0.98824 / 2020 0.97418 / 2021 0.98909). Gain vs parent +0.00004 (per fold 2019 +0.00003, 2020 +0.00013, 2021 -0.00005); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.933, Songa_G1 0.996, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Noise: 0.98421 vs E0088 0.98419. The level-model line is saturated.
