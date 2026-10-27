# E0009 constraints

**Hypothesis.** Min flow and min volume constraints force production regardless of price; Lio runs 46 percent of hours with price below its water value and its outlet river has a min flow requirement.

**Change vs parent (E0001).** add feature group constraints (14 features)

**Result.** dev CV 0.92851 (2019 0.93631 / 2020 0.92357 / 2021 0.92565), seed std 0.00024. Gain vs parent +0.01263 (per fold 2019 +0.00756, 2020 +0.01428, 2021 +0.01604); noise threshold 0.00151.
Runtime 4.7 min on IDUN idun-03-16 | 16 cpus | job 25801814; 32 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.945, Tokke_G1 0.960, Tokke_G2 0.948, Tokke_G3 0.958, Tokke_G4 0.945, Lio_G1 0.955, Byrte_G1 0.995, Vinje_G1 0.711, Vinje_G2 0.707, Vinje_G3 0.742, Haukeli_G1 0.759, Songa_G1 0.985, Kjela_G1 0.970, Vesle Kjela_G1 0.991

**Status.** dropped as a single change (round 1). Real gain; re-tested on top of E0004 in E0014.
