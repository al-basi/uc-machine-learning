# E0019 econ_volfut

**Hypothesis.** Round 3 of forward selection: add volume_future on top of base + wv_all + econ.

**Change vs parent (E0012).** add feature group volume_future to E0012

**Result.** dev CV 0.97803 (2019 0.98566 / 2020 0.96838 / 2021 0.98004), seed std 0.00064. Gain vs parent +0.00135 (per fold 2019 +0.00064, 2020 +0.00229, 2021 +0.00112); noise threshold 0.00128.
Runtime 9.6 min on IDUN idun-03-07 | 16 cpus | job 25801994; 82 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.980, Tokke_G2 0.980, Tokke_G3 0.983, Tokke_G4 0.980, Lio_G1 0.964, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.977, Vinje_G3 0.955, Haukeli_G1 0.926, Songa_G1 0.995, Kjela_G1 0.979, Vesle Kjela_G1 0.991

**Status.** dropped in round 3 (smaller gain than E0018 constraints); re-tested on top of E0018 in round 4.
