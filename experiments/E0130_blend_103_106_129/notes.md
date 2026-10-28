# E0130 blend_103_106_129

**Hypothesis.** As E0127 with the 6-seed per-plant member E0129, to judge the borderline gain with less seed noise.

**Change vs parent (E0108).** plain logit average of E0103 + E0106 + E0129 (6-seed per-plant)

**Result.** dev CV 0.98387 (2019 0.98858 / 2020 0.97305 / 2021 0.98997). Gain vs parent -0.00024 (per fold 2019 +0.00031, 2020 -0.00154, 2021 +0.00052); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.991, Tokke_G2 0.988, Tokke_G3 0.992, Tokke_G4 0.988, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.977, Vinje_G3 0.949, Haukeli_G1 0.933, Songa_G1 0.997, Kjela_G1 0.986, Vesle Kjela_G1 0.987

**Status.** Noise: with 6 seeds the per-plant addition gives +0.000215 vs E0108, below the 0.00024 threshold, and still costs 0.001 in 2020. The per-plant line is closed.
