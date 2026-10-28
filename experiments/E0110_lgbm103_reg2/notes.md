# E0110 lgbm103_reg2

**Hypothesis.** Regularisation helped (E0103); a further step (min_data_in_leaf 5000, lambda_l2 30) may help more, or show where it turns.

**Change vs parent (E0103).** E0103 with min_data_in_leaf 2000 -> 5000, lambda_l2 10 -> 30

**Result.** dev CV 0.98364 (2019 0.98849 / 2020 0.97350 / 2021 0.98893), seed std 0.00021. Gain vs parent +0.00019 (per fold 2019 +0.00004, 2020 +0.00047, 2021 +0.00007); noise threshold 0.00041.
Runtime 34.7 min on IDUN idun-05-22 | 16 cpus | job 25818244; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.930, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Noise vs E0103 (+0.00019, threshold 0.00024); 2020 keeps improving with more regularisation, other years flat, seed std doubles. Regularisation has flattened out.
