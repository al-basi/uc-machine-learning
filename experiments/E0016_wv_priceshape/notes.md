# E0016 wv_priceshape

**Hypothesis.** Round 2: price shape (+0.003 alone) on top of wv_all; timing may matter more once the weekly level is right.

**Change vs parent (E0004).** add feature group price_shape to E0004

**Result.** dev CV 0.97315 (2019 0.98473 / 2020 0.95579 / 2021 0.97892), seed std 0.00052. Gain vs parent +0.00113 (per fold 2019 +0.00052, 2020 +0.00099, 2021 +0.00188); noise threshold 0.00156.
Runtime 7.9 min on IDUN idun-03-16 | 16 cpus | job 25801857; 54 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.973, Tokke_G1 0.979, Tokke_G2 0.981, Tokke_G3 0.982, Tokke_G4 0.978, Lio_G1 0.968, Byrte_G1 0.996, Vinje_G1 0.977, Vinje_G2 0.973, Vinje_G3 0.952, Haukeli_G1 0.885, Songa_G1 0.993, Kjela_G1 0.976, Vesle Kjela_G1 0.991

**Status.** dropped in round 2 (smaller gain than E0012 econ); the group is re-tested on top of E0012 in round 3.
