# E0100 blend_98_87

**Hypothesis.** E0098 (spill) is better than E0070 in 2019/2021 and worse in 2020, the opposite of E0087; in the blend with E0087 it may keep both gains.

**Change vs parent (E0088).** plain logit average of E0098 + E0087 (E0098 replaces E0070)

**Result.** dev CV 0.98378 (2019 0.98836 / 2020 0.97361 / 2021 0.98935). Gain vs parent -0.00002 (per fold 2019 +0.00016, 2020 -0.00043, 2021 +0.00021); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.991, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.952, Haukeli_G1 0.933, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.988

**Status.** Noise vs E0088: +0.00012 (threshold 0.0002).
