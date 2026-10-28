# E0132 level_cross

**Hypothesis.** Units share reservoirs and one market, so SHOP allocates a weekly production across the system; the predicted weekly levels of the other 13 units (stage-1 logits, no labels) tell each unit whether it is the marginal producer this week.

**Change vs parent (E0106).** E0106 with level_cross true (14 columns level_u0..13 = stage-1 logits of all units in the case)

**Result.** dev CV 0.98422 (2019 0.98754 / 2020 0.97657 / 2021 0.98856), seed std 0.00015. Gain vs parent +0.00068 (per fold 2019 +0.00013, 2020 +0.00177, 2021 +0.00013); noise threshold 0.00029.
Runtime 29.7 min on IDUN idun-04-02 | 16 cpus | job 25823015; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.956, Haukeli_G1 0.943, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.986

**Status.** Cross-unit stage-1 levels: +0.00068 over E0106, mostly 2020 (+0.0018); every unit sees the predicted weekly levels of the others.
