# E0116 blend_103_114

**Hypothesis.** Averaging 6 seeds (E0103 seeds 0-2 + E0114 seeds 3-5) instead of 3 lowers variance enough to matter.

**Change vs parent (E0103).** plain logit average of E0103 + E0114 (= 6-seed E0103)

**Result.** dev CV 0.98374 (2019 0.98862 / 2020 0.97347 / 2021 0.98913). Gain vs parent +0.00029 (per fold 2019 +0.00016, 2020 +0.00043, 2021 +0.00027); noise threshold 0.00024.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.930, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Noise: 6 seeds = 3 seeds (0.98372 vs 0.98373).
