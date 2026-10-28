# E0129 lgbm124_6seeds

**Hypothesis.** 6-seed per-plant member (E0124 + E0128) for judging E0127 with less seed noise.

**Change vs parent (E0124).** equal logit average of E0124 (seeds 0-2) and E0128 (seeds 3-5)

**Result.** dev CV 0.98271 (2019 0.98831 / 2020 0.96907 / 2021 0.99074). Gain vs parent +0.00009 (per fold 2019 +0.00013, 2020 -0.00006, 2021 +0.00019); noise threshold 0.00021.
Runtime 0.0 min on local (average of E0124 + E0128); ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.991, Tokke_G2 0.987, Tokke_G3 0.992, Tokke_G4 0.988, Lio_G1 0.988, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.974, Vinje_G3 0.946, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.987, Vesle Kjela_G1 0.987

**Status.** 6-seed per-plant member.
