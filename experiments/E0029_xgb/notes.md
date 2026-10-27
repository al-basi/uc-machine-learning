# E0029 xgb

**Hypothesis.** A second GBDT family with different split finding (XGBoost hist, loss-guided leaves) on the same 76 features gives a comparable model whose errors are partly uncorrelated, useful for blending and as a second predictor type.

**Change vs parent (E0018).** model family LightGBM -> XGBoost (hist, lossguide, 127 leaves, eta 0.1, 400 rounds)

**Result.** dev CV 0.97873 (2019 0.98450 / 2020 0.96928 / 2021 0.98241), seed std 0.00003. Gain vs parent +0.00016 (per fold 2019 -0.00063, 2020 +0.00088, 2021 +0.00022); noise threshold 0.00109.
Runtime 11.0 min on IDUN idun-04-06 | 16 cpus | job 25802375; 88 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.981, Tokke_G2 0.982, Tokke_G3 0.984, Tokke_G4 0.979, Lio_G1 0.980, Byrte_G1 0.997, Vinje_G1 0.978, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.927, Songa_G1 0.991, Kjela_G1 0.977, Vesle Kjela_G1 0.988

**Status.** kept as second GBDT family: dev CV 0.97873 vs LightGBM E0018 0.97857 (difference +0.00016, below noise, so equivalent), much lower seed std (0.00003). Used for blending.
