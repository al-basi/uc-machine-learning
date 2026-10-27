# E0022 econ_inflowall

**Hypothesis.** Round 3 of forward selection: add inflow_all on top of base + wv_all + econ.

**Change vs parent (E0012).** add feature group inflow_all to E0012

**Result.** dev CV 0.97791 (2019 0.98561 / 2020 0.96795 / 2021 0.98016), seed std 0.00020. Gain vs parent +0.00123 (per fold 2019 +0.00059, 2020 +0.00186, 2021 +0.00124); noise threshold 0.00058.
Runtime 10.7 min on IDUN idun-03-16 | 16 cpus | job 25801997; 92 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.980, Tokke_G2 0.980, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.969, Byrte_G1 0.998, Vinje_G1 0.980, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.917, Songa_G1 0.993, Kjela_G1 0.980, Vesle Kjela_G1 0.990

**Status.** dropped in round 3 (smaller gain than E0018 constraints); re-tested on top of E0018 in round 4.
