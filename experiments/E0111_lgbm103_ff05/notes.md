# E0111 lgbm103_ff05

**Hypothesis.** Column subsampling is another regulariser; feature_fraction 0.5 forces trees to use the many redundant threshold features in turn.

**Change vs parent (E0103).** E0103 with feature_fraction 0.8 -> 0.5

**Result.** dev CV 0.98278 (2019 0.98822 / 2020 0.97235 / 2021 0.98777), seed std 0.00032. Gain vs parent -0.00067 (per fold 2019 -0.00024, 2020 -0.00069, 2021 -0.00109); noise threshold 0.00065.
Runtime 23.0 min on IDUN idun-03-23 | 16 cpus | job 25818529; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.981, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.932, Songa_G1 0.996, Kjela_G1 0.985, Vesle Kjela_G1 0.988

**Status.** Dropped: -0.0007 vs E0103.
