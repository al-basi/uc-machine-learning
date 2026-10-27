# E0078 lgbm70_optuna29

**Hypothesis.** Optuna E0054 (on the E0046 features) best trial 29 (+0.0011 over the hand-set reference, seed 0): smaller leaves (min_data 100) with a large min_gain_to_split 0.40, ff 0.85, bf 0.71, l2 0.26, lr 0.044 / 905 rounds. Should transfer to the E0070 features (same family, superset).

**Change vs parent (E0070).** LightGBM params from E0054 trial 29

**Result.** dev CV 0.98298 (2019 0.98841 / 2020 0.97198 / 2021 0.98856), seed std 0.00022. Gain vs parent -0.00005 (per fold 2019 +0.00004, 2020 -0.00017, 2021 -0.00003); noise threshold 0.00043.
Runtime 28.4 min on IDUN idun-04-03 | 16 cpus | job 25806303; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.923, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Dropped: -0.00006 vs E0070. The Optuna gain found on the E0046 features with lr 0.044 is already captured by E0070's lr 0.05 / 900 rounds.
