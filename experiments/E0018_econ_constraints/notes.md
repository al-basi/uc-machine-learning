# E0018 econ_constraints

**Hypothesis.** Round 3 of forward selection: add constraints on top of base + wv_all + econ.

**Change vs parent (E0012).** add feature group constraints to E0012

**Result.** dev CV 0.97857 (2019 0.98513 / 2020 0.96840 / 2021 0.98219), seed std 0.00055. Gain vs parent +0.00190 (per fold 2019 +0.00011, 2020 +0.00231, 2021 +0.00327); noise threshold 0.00109.
Runtime 9.8 min on IDUN idun-03-07 | 16 cpus | job 25801993; 88 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.981, Tokke_G2 0.981, Tokke_G3 0.984, Tokke_G4 0.981, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.977, Vinje_G3 0.955, Haukeli_G1 0.912, Songa_G1 0.993, Kjela_G1 0.978, Vesle Kjela_G1 0.990

**Status.** kept (round-3 winner, +0.0019, positive in all folds, above the 0.0011 noise threshold). Parent of round 4; holdout look queued.
