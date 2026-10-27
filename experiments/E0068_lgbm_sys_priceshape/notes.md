# E0068 lgbm_sys_priceshape

**Hypothesis.** Greedy round 5 on E0046: weekly price shape (price_shape, +0.0009 in round 4) re-tested on the new parent.

**Change vs parent (E0046).** add feature group price_shape (10)

**Result.** dev CV 0.98151 (2019 0.98720 / 2020 0.96902 / 2021 0.98833), seed std 0.00051. Gain vs parent +0.00034 (per fold 2019 +0.00019, 2020 +0.00088, 2021 -0.00005); noise threshold 0.00101.
Runtime 9.4 min on IDUN idun-03-03 | 16 cpus | job 25804282; 131 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.954, Haukeli_G1 0.916, Songa_G1 0.995, Kjela_G1 0.980, Vesle Kjela_G1 0.991

**Status.** Greedy round 5 on E0046: below the noise threshold 0.00098 (E0046 6-seed std 0.00049). Candidate ingredient for the combination test E0069/E0070.
