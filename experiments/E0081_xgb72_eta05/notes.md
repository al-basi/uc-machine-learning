# E0081 xgb72_eta05

**Hypothesis.** Lower learning rate made LightGBM more accurate and far more seed-stable (E0049, E0070); the same should hold for XGBoost.

**Change vs parent (E0072).** eta 0.1 -> 0.05, rounds 400 -> 800

**Result.** dev CV 0.98272 (2019 0.98729 / 2020 0.97349 / 2021 0.98738), seed std 0.00023. Gain vs parent +0.00073 (per fold 2019 +0.00011, 2020 +0.00119, 2021 +0.00090); noise threshold 0.00046.
Holdout 2022: 0.98862.
Runtime 29.6 min on IDUN idun-04-03 | 16 cpus | job 25806457; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.985, Lio_G1 0.980, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.934, Songa_G1 0.996, Kjela_G1 0.983, Vesle Kjela_G1 0.986

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.52103 (folds 2019 0.5812, 2020 0.4734, 2021 0.5086).

**Status.** Diverse candidate (XGBoost). +0.0007 vs E0072 (threshold 0.00022), positive in all folds (2019 +0.0001, 2020 +0.0012, 2021 +0.0009); seed std 0.00023; holdout 2022 0.98862 (E0072 0.98855); label shuffle (cell) 0.521. Pending: notebook reproduction.
