# E0007 vol_all

**Hypothesis.** Start storage of all reservoirs (fill fraction) tells which reservoirs are near full (spill risk, must run) or near empty (cannot run), also for coupled downstream plants.

**Change vs parent (E0001).** add feature group vol_all (15 features)

**Result.** dev CV 0.92677 (2019 0.93469 / 2020 0.92278 / 2021 0.92284), seed std 0.00041. Gain vs parent +0.01089 (per fold 2019 +0.00594, 2020 +0.01349, 2021 +0.01323); noise threshold 0.00151.
Runtime 5.8 min on IDUN idun-04-03 | 16 cpus | job 25801812; 33 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.939, Tokke_G1 0.957, Tokke_G2 0.932, Tokke_G3 0.947, Tokke_G4 0.928, Lio_G1 0.947, Byrte_G1 0.995, Vinje_G1 0.716, Vinje_G2 0.706, Vinje_G3 0.732, Haukeli_G1 0.777, Songa_G1 0.987, Kjela_G1 0.972, Vesle Kjela_G1 0.991

**Status.** dropped as a single change (round 1). Real gain; re-tested on top of E0004 in E0015.
