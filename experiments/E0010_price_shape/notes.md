# E0010 price_shape

**Hypothesis.** Within-day and remaining-horizon price ranks, day-level z-scores and local price differences describe when inside a day a unit runs (timing), complementing the weekly level.

**Change vs parent (E0001).** add feature group price_shape (10 features)

**Result.** dev CV 0.91922 (2019 0.93249 / 2020 0.91274 / 2021 0.91243), seed std 0.00169. Gain vs parent +0.00334 (per fold 2019 +0.00375, 2020 +0.00345, 2021 +0.00281); noise threshold 0.00337.
Runtime 4.6 min on IDUN idun-04-10 | 16 cpus | job 25801815; 27 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.940, Tokke_G1 0.945, Tokke_G2 0.919, Tokke_G3 0.930, Tokke_G4 0.914, Lio_G1 0.950, Byrte_G1 0.996, Vinje_G1 0.698, Vinje_G2 0.696, Vinje_G3 0.738, Haukeli_G1 0.765, Songa_G1 0.986, Kjela_G1 0.968, Vesle Kjela_G1 0.992

**Status.** dropped as a single change (round 1): +0.0033, above threshold but small. Re-tested on top of E0004 in E0016.
