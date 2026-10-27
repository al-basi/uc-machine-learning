# E0075 lgbm70_budget

**Hypothesis.** Greedy round 6 on E0070: water budget hours of the intake reservoir.

**Change vs parent (E0070).** add feature group budget (3)

**Result.** dev CV 0.98264 (2019 0.98824 / 2020 0.97093 / 2021 0.98874), seed std 0.00009. Gain vs parent -0.00040 (per fold 2019 -0.00013, 2020 -0.00122, 2021 +0.00015); noise threshold 0.00023.
Runtime 28.5 min on IDUN idun-03-03 | 16 cpus | job 25805710; 180 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.991, Tokke_G2 0.985, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.954, Haukeli_G1 0.919, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.992

**Status.** Dropped: -0.0004 vs E0070.
