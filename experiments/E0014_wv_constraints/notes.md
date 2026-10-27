# E0014 wv_constraints

**Hypothesis.** Round 2: constraints (+0.013 alone) on top of wv_all.

**Change vs parent (E0004).** add feature group constraints to E0004

**Result.** dev CV 0.97426 (2019 0.98427 / 2020 0.95722 / 2021 0.98130), seed std 0.00025. Gain vs parent +0.00225 (per fold 2019 +0.00006, 2020 +0.00242, 2021 +0.00426); noise threshold 0.00156.
Runtime 7.3 min on IDUN idun-04-02 | 16 cpus | job 25801855; 59 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.974, Tokke_G1 0.980, Tokke_G2 0.980, Tokke_G3 0.983, Tokke_G4 0.979, Lio_G1 0.982, Byrte_G1 0.994, Vinje_G1 0.976, Vinje_G2 0.972, Vinje_G3 0.952, Haukeli_G1 0.885, Songa_G1 0.992, Kjela_G1 0.977, Vesle Kjela_G1 0.991

**Status.** dropped in round 2 (smaller gain than E0012 econ); the group is re-tested on top of E0012 in round 3.
