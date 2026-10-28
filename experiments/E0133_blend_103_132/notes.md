# E0133 blend_103_132

**Hypothesis.** The cross-unit level model E0132 (+0.0007 over E0106, 3/3 folds) replaces E0106 in the level blend.

**Change vs parent (E0108).** plain logit average of E0103 + E0132 (E0132 replaces E0106)

**Result.** dev CV 0.98433 (2019 0.98824 / 2020 0.97532 / 2021 0.98942). Gain vs parent +0.00022 (per fold 2019 -0.00003, 2020 +0.00072, 2021 -0.00003); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.938, Songa_G1 0.996, Kjela_G1 0.982, Vesle Kjela_G1 0.987

**Status.** E0132 replaces E0106 in the E0108 blend: +0.00036 vs E0108, 3/3 folds. Holdout, shuffle of E0132 and notebook verification pending.
