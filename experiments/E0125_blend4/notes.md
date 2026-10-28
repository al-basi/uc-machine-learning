# E0125 blend4

**Hypothesis.** The members of E0088 (E0070, E0087) and E0108 (E0103, E0106) differ in regularisation; averaging all four adds model diversity on top of E0108.

**Change vs parent (E0108).** plain logit average of E0070 + E0087 + E0103 + E0106

**Result.** dev CV 0.98408 (2019 0.98832 / 2020 0.97451 / 2021 0.98940). Gain vs parent -0.00003 (per fold 2019 +0.00006, 2020 -0.00008, 2021 -0.00005); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.934, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.988

**Status.** Noise vs E0108 (-0.00007).
