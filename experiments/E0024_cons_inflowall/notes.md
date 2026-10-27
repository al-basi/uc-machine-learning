# E0024 cons_inflowall

**Hypothesis.** Round 4 of forward selection: add inflow_all on top of base + wv_all + econ + constraints.

**Change vs parent (E0018).** add feature group inflow_all to E0018

**Result.** dev CV 0.97915 (2019 0.98547 / 2020 0.96899 / 2021 0.98297), seed std 0.00037. Gain vs parent +0.00057 (per fold 2019 +0.00034, 2020 +0.00060, 2021 +0.00078); noise threshold 0.00109.
Runtime 11.9 min on IDUN idun-04-02 | 16 cpus | job 25802264; 106 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.980, Tokke_G2 0.981, Tokke_G3 0.983, Tokke_G4 0.980, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.956, Haukeli_G1 0.919, Songa_G1 0.993, Kjela_G1 0.979, Vesle Kjela_G1 0.990

**Status.** dropped: +0.0006, below the noise threshold 0.0011.
