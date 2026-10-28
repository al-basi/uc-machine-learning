# E0101 lgbm70_inflowhr

**Hypothesis.** When in the week the inflow arrives (not only its weekly mean) matters for cascades, e.g. whether Vinjevatn fills early or late.

**Change vs parent (E0070).** E0070 + inflow_hr (18 hourly inflow / weekly mean features)

**Result.** dev CV 0.98263 (2019 0.98827 / 2020 0.97136 / 2021 0.98826), seed std 0.00070. Gain vs parent -0.00040 (per fold 2019 -0.00009, 2020 -0.00079, 2021 -0.00033); noise threshold 0.00140.
Runtime 31.1 min on IDUN idun-03-02 | 16 cpus | job 25812551; 195 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.925, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Dropped: -0.0004 vs E0070 and much higher seed variance.
