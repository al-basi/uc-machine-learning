# E0105 blend_103_87

**Hypothesis.** The better regularised LightGBM E0103 in place of E0070 improves the level blend.

**Change vs parent (E0088).** plain logit average of E0103 + E0087 (E0103 replaces E0070)

**Result.** dev CV 0.98399 (2019 0.98831 / 2020 0.97436 / 2021 0.98931). Gain vs parent +0.00019 (per fold 2019 +0.00010, 2020 +0.00031, 2021 +0.00017); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.934, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Noise vs E0088 (+0.00014).
