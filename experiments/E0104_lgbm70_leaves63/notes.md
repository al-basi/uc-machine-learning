# E0104 lgbm70_leaves63

**Hypothesis.** Smaller trees (63 leaves, 1800 rounds) learn fewer high-order interactions that may be year-specific.

**Change vs parent (E0070).** E0070 with num_leaves 127 -> 63, rounds 900 -> 1800

**Result.** dev CV 0.98265 (2019 0.98831 / 2020 0.97167 / 2021 0.98796), seed std 0.00011. Gain vs parent -0.00039 (per fold 2019 -0.00006, 2020 -0.00048, 2021 -0.00063); noise threshold 0.00023.
Runtime 48.1 min on IDUN idun-05-09 | 16 cpus | job 25813035; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.920, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.0004 vs E0070.
