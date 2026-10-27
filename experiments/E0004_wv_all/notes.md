# E0004 wv_all

**Hypothesis.** Units respond to water values of reservoirs other than their intake (Vinje follows its outlet Vinjevatn, AUC 0.88 vs 0.76). Giving price minus the end water value of all 9 water value groups, their levels and start-to-end trends lets the model pick the relevant thresholds per unit.

**Change vs parent (E0001).** add feature group wv_all (27 features)

**Result.** dev CV 0.97202 (2019 0.98421 / 2020 0.95480 / 2021 0.97704), seed std 0.00078. Gain vs parent +0.05613 (per fold 2019 +0.05547, 2020 +0.04551, 2021 +0.06743); noise threshold 0.00156.
Runtime 5.9 min on IDUN idun-03-07 | 16 cpus | job 25801810; 45 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.974, Tokke_G1 0.978, Tokke_G2 0.977, Tokke_G3 0.980, Tokke_G4 0.977, Lio_G1 0.967, Byrte_G1 0.994, Vinje_G1 0.976, Vinje_G2 0.971, Vinje_G3 0.951, Haukeli_G1 0.888, Songa_G1 0.992, Kjela_G1 0.976, Vesle Kjela_G1 0.991

**Leakage audit.** (1) New features: price of the case week (hours d 00:00 to d+7 00:00) minus the end water value (d+7) of each of the 9 water value groups, the end water value itself and start (d) minus end. Raw columns: Historical_day_ahead_price (case hours only) and Synthetic_water_value (rows d and d+7 only). Both exist for every test case (water values run to 2025-01-01). (2) Label shuffle test: see E0012 (superset of these features). A first version of the test permuted label blocks across all years (0.622) and was flawed, because validation-year blocks and their yearly ON rate moved into training; replaced by within-year permutation. (3) Gain shows in every dev year: 2019 +0.0555, 2020 +0.0455, 2021 +0.0674. (4) uses_future_volume = false.

**Status.** kept (round-1 winner of forward selection). Holdout look and corrected label shuffle tests are run on E0004/E0012.
