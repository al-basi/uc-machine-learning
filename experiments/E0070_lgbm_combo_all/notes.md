# E0070 lgbm_combo_all

**Hypothesis.** As E0069, plus the two weaker positive groups of round 5 (inflow_all +0.0005, price_shape +0.0003).

**Change vs parent (E0046).** E0069 + inflow_all (18) + price_shape (10)

**Result.** dev CV 0.98304 (2019 0.98837 / 2020 0.97215 / 2021 0.98859), seed std 0.00011. Gain vs parent +0.00186 (per fold 2019 +0.00136, 2020 +0.00402, 2021 +0.00021); noise threshold 0.00101.
Holdout 2022: 0.98931.
Runtime 26.0 min on IDUN idun-03-03 | 16 cpus | job 25804334; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.926, Songa_G1 0.996, Kjela_G1 0.985, Vesle Kjela_G1 0.990

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.54081 (folds 2019 0.5866, 2020 0.5011, 2021 0.5347).

**Status.** Candidate. +0.0019 vs E0046 (threshold 0.00098), positive in all folds (2019 +0.0014, 2020 +0.0040, 2021 +0.0002), seed std 0.00011; holdout 2022 0.98931 (E0046 0.98797); label shuffle (cell) 0.541 (fold values 0.50-0.59, in the range of earlier audits). The individually sub-threshold changes (Haukeli system econ, lr 0.05 / 900 rounds, start storage, inflow and price shape of all reservoirs) add up. Pending: notebook reproduction.
