# E0094 lgbm87_lvl10

**Hypothesis.** A finer inner split (10 time blocks instead of 5) gives stage 2 out-of-fold level predictions that look more like the ones it sees at test time.

**Change vs parent (E0087).** E0087 with level_folds 10

**Result.** dev CV 0.98344 (2019 0.98743 / 2020 0.97533 / 2021 0.98757), seed std 0.00017. Gain vs parent +0.00011 (per fold 2019 +0.00011, 2020 +0.00065, 2021 -0.00044); noise threshold 0.00035.
Runtime 27.9 min on IDUN idun-03-04 | 16 cpus | job 25809628; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.982, Byrte_G1 0.997, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.938, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.986

**Status.** Noise vs E0087 (+0.0001, 2/3 folds but below threshold).
