# E0139 level_cross_milp

**Hypothesis.** The MILP schedule features (E0138) also help the cross-unit level model, the other half of E0133.

**Change vs parent (E0132).** E0132 + milp (5 features from the MILP schedule)

**Result.** dev CV 0.98696 (2019 0.98858 / 2020 0.98378 / 2021 0.98853), seed std 0.00003. Gain vs parent +0.00274 (per fold 2019 +0.00104, 2020 +0.00721, 2021 -0.00003); noise threshold 0.00029.
Runtime 29.5 min on IDUN idun-04-02 | 16 cpus | job 25823912; 182 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.990, Tokke_G3 0.992, Tokke_G4 0.990, Lio_G1 0.985, Byrte_G1 0.999, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.956, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.990

**Status.** MILP features on the cross-unit level model: +0.0027 over E0132 (2020 +0.0072).
