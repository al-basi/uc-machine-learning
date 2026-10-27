# E0072 xgb_combo_all

**Hypothesis.** XGBoost on the E0070 feature set (adds Haukeli econ, vol_all, inflow_all, price_shape to the E0046 features), as the diverse second tree model for a blend and a second final candidate.

**Change vs parent (E0050).** features: E0046 groups -> E0070 groups (+ sys_econ_hv, vol_all, inflow_all, price_shape)

**Result.** dev CV 0.98199 (2019 0.98718 / 2020 0.97230 / 2021 0.98648), seed std 0.00011. Gain vs parent +0.00071 (per fold 2019 +0.00122, 2020 +0.00152, 2021 -0.00061); noise threshold 0.00036.
Holdout 2022: 0.98855.
Runtime 13.0 min on IDUN idun-04-27 | 16 cpus | job 25805503; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.985, Lio_G1 0.979, Byrte_G1 0.997, Vinje_G1 0.984, Vinje_G2 0.976, Vinje_G3 0.950, Haukeli_G1 0.933, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.986

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.53166 (folds 2019 0.5648, 2020 0.4620, 2021 0.5681).

**Status.** Diverse candidate (different model family). +0.0007 vs E0050 (threshold 0.00036; 2019 +0.0012, 2020 +0.0015, 2021 -0.0006); holdout 2022 0.98855 (E0050 0.98758, E0046 0.98797; below E0070 0.98931); label shuffle (cell) 0.532; notebook verified on IDUN 4 cpu / 32 GB in 16.0 min, peak 14.4 GB, identical predictions.
