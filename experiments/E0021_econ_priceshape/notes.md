# E0021 econ_priceshape

**Hypothesis.** Round 3 of forward selection: add price_shape on top of base + wv_all + econ.

**Change vs parent (E0012).** add feature group price_shape to E0012

**Result.** dev CV 0.97734 (2019 0.98499 / 2020 0.96692 / 2021 0.98010), seed std 0.00026. Gain vs parent +0.00066 (per fold 2019 -0.00003, 2020 +0.00083, 2021 +0.00118); noise threshold 0.00058.
Runtime 10.6 min on IDUN idun-04-02 | 16 cpus | job 25801996; 83 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.976, Tokke_G1 0.981, Tokke_G2 0.980, Tokke_G3 0.983, Tokke_G4 0.979, Lio_G1 0.967, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.977, Vinje_G3 0.956, Haukeli_G1 0.914, Songa_G1 0.992, Kjela_G1 0.977, Vesle Kjela_G1 0.990

**Status.** dropped in round 3 (smaller gain than E0018 constraints); re-tested on top of E0018 in round 4.
