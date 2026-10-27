# E0013 wv_volfut

**Hypothesis.** Round 2: volume_future (+0.017 alone) on top of wv_all; flagged uses_future_volume.

**Change vs parent (E0004).** add feature group volume_future to E0004

**Result.** dev CV 0.97360 (2019 0.98437 / 2020 0.95760 / 2021 0.97882), seed std 0.00080. Gain vs parent +0.00158 (per fold 2019 +0.00016, 2020 +0.00280, 2021 +0.00178); noise threshold 0.00159.
Runtime 7.2 min on IDUN idun-03-07 | 16 cpus | job 25801854; 53 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.974, Tokke_G1 0.979, Tokke_G2 0.980, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.964, Byrte_G1 0.996, Vinje_G1 0.977, Vinje_G2 0.972, Vinje_G3 0.950, Haukeli_G1 0.892, Songa_G1 0.994, Kjela_G1 0.976, Vesle Kjela_G1 0.991

**Status.** dropped in round 2 (smaller gain than E0012 econ); the group is re-tested on top of E0012 in round 3.
