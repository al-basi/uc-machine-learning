# E0012 wv_econ

**Hypothesis.** Round 2 of forward selection: econ (run/start-cost economics) was the second best single group (+0.039 over E0001) and should still add on top of wv_all.

**Change vs parent (E0004).** add feature group econ to E0004

**Result.** dev CV 0.97668 (2019 0.98502 / 2020 0.96609 / 2021 0.97892), seed std 0.00029. Gain vs parent +0.00466 (per fold 2019 +0.00081, 2020 +0.01129, 2021 +0.00188); noise threshold 0.00156.
Runtime 8.6 min on IDUN idun-03-07 | 16 cpus | job 25801829; 74 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.975, Tokke_G1 0.980, Tokke_G2 0.980, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.964, Byrte_G1 0.998, Vinje_G1 0.980, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.914, Songa_G1 0.992, Kjela_G1 0.976, Vesle Kjela_G1 0.990

**Status.** kept (round-2 winner, +0.0047, positive in all folds, above the 0.0016 noise threshold). Parent of round 3.
