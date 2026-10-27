# E0011 volume_future

**Hypothesis.** AGENT_GOAL 9.2: realised daily storage inside the week plus inflow gives the water released per day; flagged uses_future_volume. Expected small gain because the realised volume is not SHOP's trajectory (correlation check).

**Change vs parent (E0001).** add feature group volume_future (8 features, uses_future_volume)

**Result.** dev CV 0.93289 (2019 0.94215 / 2020 0.92556 / 2021 0.93096), seed std 0.00093. Gain vs parent +0.01701 (per fold 2019 +0.01341, 2020 +0.01627, 2021 +0.02134); noise threshold 0.00186.
Runtime 4.8 min on IDUN idun-04-10 | 16 cpus | job 25801816; 26 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.939, Tokke_G1 0.945, Tokke_G2 0.922, Tokke_G3 0.933, Tokke_G4 0.918, Lio_G1 0.945, Byrte_G1 0.996, Vinje_G1 0.817, Vinje_G2 0.818, Vinje_G3 0.829, Haukeli_G1 0.805, Songa_G1 0.988, Kjela_G1 0.968, Vesle Kjela_G1 0.991

**Status.** dropped as a single change (round 1). Gain +0.017 with uses_future_volume = true; much smaller than the water value groups, consistent with the finding that realised storage is not SHOP's trajectory. Re-tested on top of E0004 in E0013.
