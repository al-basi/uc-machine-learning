# E0076 lgbm70_seeds345

**Hypothesis.** Seed variance measurement of the new best E0070 (3-seed std 0.00011 looks small; the 2020 fold was very seed-sensitive for E0046).

**Change vs parent (E0070).** identical to E0070, seeds [3, 4, 5]; no holdout, no full fit

**Result.** dev CV 0.98302 (2019 0.98842 / 2020 0.97188 / 2021 0.98877), seed std 0.00010. Gain vs parent -0.00001 (per fold 2019 +0.00005, 2020 -0.00027, 2021 +0.00018); noise threshold 0.00023.
Runtime 32.9 min on IDUN idun-03-12 | 16 cpus | job 25805713; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.925, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Measurement only: E0070 with seeds 3-5 gives 0.98302 (seeds 0-2: 0.98304). Six-seed std about 0.0001, so lr 0.05 / 900 rounds made the model far more seed-stable than E0046 (0.00049); noise threshold for children of E0070 = 0.0002.
