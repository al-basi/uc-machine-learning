# E0086 lgbm80_lr_half

**Hypothesis.** E0080 (Optuna-best regularisation at lr 0.037) was +0.00018 over E0070 in all folds; at half the learning rate with doubled rounds the regularised trees may gain more.

**Change vs parent (E0080).** learning_rate 0.0374 -> 0.0187, rounds 1071 -> 2142

**Result.** dev CV 0.98335 (2019 0.98849 / 2020 0.97273 / 2021 0.98883), seed std 0.00018. Gain vs parent +0.00013 (per fold 2019 -0.00007, 2020 +0.00031, 2021 +0.00016); noise threshold 0.00036.
Runtime 77.7 min on IDUN idun-03-11 | 16 cpus | job 25806748; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Noise: 0.98335 vs E0085 0.98331 (+0.00004).
