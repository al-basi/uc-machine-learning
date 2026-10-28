# E0107 lgbm103_lr025

**Hypothesis.** The lower learning rate that helped E0070 (E0085) adds on top of the regularisation of E0103.

**Change vs parent (E0103).** E0103 with lr 0.025 / 1800 rounds

**Result.** dev CV 0.98346 (2019 0.98853 / 2020 0.97287 / 2021 0.98897), seed std 0.00010. Gain vs parent +0.00001 (per fold 2019 +0.00008, 2020 -0.00016, 2021 +0.00011); noise threshold 0.00024.
Runtime 61.5 min on IDUN idun-05-15 | 16 cpus | job 25813492; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.928, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Noise vs E0103 (+0.00001): lower lr adds nothing on top of the regularisation.
