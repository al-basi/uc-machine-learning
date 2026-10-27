# E0074 lgbm70_prehist

**Hypothesis.** Greedy round 6 on E0070: prices of the 24 h before the start (initial unit status proxy).

**Change vs parent (E0070).** add feature group prehist (10)

**Result.** dev CV 0.98270 (2019 0.98837 / 2020 0.97110 / 2021 0.98863), seed std 0.00021. Gain vs parent -0.00034 (per fold 2019 +0.00000, 2020 -0.00106, 2021 +0.00004); noise threshold 0.00042.
Runtime 27.6 min on IDUN idun-05-35 | 16 cpus | job 25805709; 187 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.923, Songa_G1 0.996, Kjela_G1 0.985, Vesle Kjela_G1 0.990

**Status.** Dropped: -0.0003 vs E0070 (threshold 0.0002).
