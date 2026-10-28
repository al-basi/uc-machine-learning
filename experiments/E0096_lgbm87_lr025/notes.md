# E0096 lgbm87_lr025

**Hypothesis.** The lower learning rate that helped E0070 in all folds (E0085) also helps the level model, and a blend of E0085 with it can replace E0088.

**Change vs parent (E0087).** E0087 with lr 0.025 / 1800 rounds

**Result.** dev CV 0.98354 (2019 0.98752 / 2020 0.97502 / 2021 0.98808), seed std 0.00008. Gain vs parent +0.00021 (per fold 2019 +0.00020, 2020 +0.00034, 2021 +0.00008); noise threshold 0.00020.
Runtime 55.9 min on IDUN idun-03-12 | 16 cpus | job 25809630; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.936, Songa_G1 0.996, Kjela_G1 0.981, Vesle Kjela_G1 0.986

**Status.** Member only: 0.98354 vs E0087 (+0.0002, 3/3 folds, at the threshold). The blend with E0085 (E0097) is equal to E0088, so it changes nothing.
