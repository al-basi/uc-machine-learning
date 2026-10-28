# E0103 lgbm70_reg

**Hypothesis.** Stronger leaf regularisation (min_data_in_leaf 2000, lambda_l2 10) makes splits less year-specific; 2020 is the year furthest from its training years.

**Change vs parent (E0070).** E0070 with min_data_in_leaf 500 -> 2000, lambda_l2 1 -> 10

**Result.** dev CV 0.98345 (2019 0.98846 / 2020 0.97304 / 2021 0.98886), seed std 0.00012. Gain vs parent +0.00041 (per fold 2019 +0.00009, 2020 +0.00089, 2021 +0.00027); noise threshold 0.00024.
Holdout 2022: 0.98951.
Runtime 28.2 min on IDUN idun-03-14 | 16 cpus | job 25813034; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.930, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.53647 (folds 2019 0.5870, 2020 0.5039, 2021 0.5185).

**Status.** Valid candidate: dev +0.0004 vs E0070 (3/3 folds), holdout 0.98951, label shuffle 0.536, notebook verified (40.2 min, 13.3 GB).
