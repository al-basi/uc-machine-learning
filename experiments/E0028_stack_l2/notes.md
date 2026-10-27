# E0028 stack_l2

**Hypothesis.** Timing inside the week is now the larger error (perfect timing would give 0.9875). A level-2 LightGBM that sees each unit's level-1 predictions in neighbouring hours, rolling means, the unit-week mean and rank, and all 14 units' predictions at the same hour can correct timing and use cross-unit coupling (Tokke follows Vinje through the tiny Vinjevatn). Level 2 is trained only on nested out-of-fold level-1 predictions.

**Change vs parent (E0018).** two-level stack on top of E0018 (level 1 = E0018 features and model, 1 seed, inner leave-one-year-out with 7 day purge; level 2 = LightGBM on 39 level-1 derived features)

**Result.** dev CV 0.98004 (2019 0.98472 / 2020 0.97253 / 2021 0.98286), seed std 0.00006. Gain vs parent +0.00146 (per fold 2019 -0.00041, 2020 +0.00413, 2021 +0.00067); noise threshold 0.00109.
Holdout 2022: 0.98242.
Runtime 4.9 min on IDUN idun-03-07 | 16 cpus | job 25802352; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.974, Tokke_G1 0.979, Tokke_G2 0.982, Tokke_G3 0.983, Tokke_G4 0.981, Lio_G1 0.977, Byrte_G1 0.997, Vinje_G1 0.980, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.928, Songa_G1 0.991, Kjela_G1 0.972, Vesle Kjela_G1 0.987

**Status.** overfit: dev CV +0.00147 over E0018 (positive in 2 of 3 folds: 2019 -0.0004, 2020 +0.0041, 2021 +0.0007), but the locked 2022 holdout falls to 0.98242, below its own level-1 (0.98411, 1 seed) and below E0018 (0.98570, 3 seeds). Per the protocol the gain is treated as overfit. Level 2 mostly helps 2020, the hardest year, and hurts the others; with only 6-7 inner years the level-2 model learns year-specific corrections. Not submitted.
