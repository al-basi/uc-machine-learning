# E0136 blend_103_132_134

**Hypothesis.** The XGBoost cross-unit level model (E0134) adds a second tree family to the E0133 level blend.

**Change vs parent (E0133).** plain logit average of E0103 + E0132 + E0134

**Result.** dev CV 0.98433 (2019 0.98824 / 2020 0.97532 / 2021 0.98942). Gain vs parent +0.00000 (per fold 2019 +0.00000, 2020 +0.00000, 2021 +0.00000); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.938, Songa_G1 0.996, Kjela_G1 0.982, Vesle Kjela_G1 0.987

**Status.** Dropped: the XGBoost level model does not add to E0133 (-0.00017).
