# E0102 lgbm70_extratrees

**Hypothesis.** Extremely randomised split thresholds (extra_trees) regularise against year-specific splits and may transfer better across years.

**Change vs parent (E0070).** E0070 with extra_trees true

**Result.** dev CV 0.98264 (2019 0.98832 / 2020 0.97114 / 2021 0.98845), seed std 0.00014. Gain vs parent -0.00040 (per fold 2019 -0.00005, 2020 -0.00101, 2021 -0.00014); noise threshold 0.00029.
Runtime 30.0 min on IDUN idun-04-01 | 16 cpus | job 25812552; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.981, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.928, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.0004 vs E0070, mostly 2020.
