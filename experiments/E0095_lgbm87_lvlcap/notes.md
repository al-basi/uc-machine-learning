# E0095 lgbm87_lvlcap

**Hypothesis.** A stronger stage-1 level model (more rounds, lower lr, 63 leaves) predicts the weekly ON fraction better.

**Change vs parent (E0087).** E0087 with level_rounds 1500, level lr 0.02, 63 leaves

**Result.** dev CV 0.98351 (2019 0.98732 / 2020 0.97503 / 2021 0.98819), seed std 0.00008. Gain vs parent +0.00018 (per fold 2019 -0.00000, 2020 +0.00035, 2021 +0.00019); noise threshold 0.00020.
Runtime 28.8 min on IDUN idun-04-03 | 16 cpus | job 25809629; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.937, Songa_G1 0.996, Kjela_G1 0.979, Vesle Kjela_G1 0.985

**Status.** Noise: 0.98351 vs E0087 0.98334 (+0.00017, below 0.0002).
