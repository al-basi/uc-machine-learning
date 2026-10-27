# E0017 wv_inflowall

**Hypothesis.** Round 2: weekly inflow of all reservoirs (+0.002 alone, not significant) on top of wv_all.

**Change vs parent (E0004).** add feature group inflow_all to E0004

**Result.** dev CV 0.97311 (2019 0.98462 / 2020 0.95580 / 2021 0.97889), seed std 0.00094. Gain vs parent +0.00109 (per fold 2019 +0.00041, 2020 +0.00100, 2021 +0.00185); noise threshold 0.00188.
Runtime 7.0 min on IDUN idun-03-16 | 16 cpus | job 25801858; 63 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.974, Tokke_G1 0.978, Tokke_G2 0.979, Tokke_G3 0.980, Tokke_G4 0.977, Lio_G1 0.969, Byrte_G1 0.995, Vinje_G1 0.975, Vinje_G2 0.971, Vinje_G3 0.951, Haukeli_G1 0.887, Songa_G1 0.993, Kjela_G1 0.979, Vesle Kjela_G1 0.990

**Status.** dropped in round 2 (smaller gain than E0012 econ); the group is re-tested on top of E0012 in round 3.
