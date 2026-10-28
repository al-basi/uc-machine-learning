# E0124 lgbm103_perplant

**Hypothesis.** Per-plant models ranked hours better within most units (E0038 vs E0018: Tokke +0.003, Lio +0.0055 per-unit AUC) but lost micro AUC through cross-unit scale; with the E0103 features and regularisation they are a blend member for E0103, which keeps the common scale.

**Change vs parent (E0103).** model type lgbm -> lgbm_per_plant (E0103 features and params)

**Result.** dev CV 0.98262 (2019 0.98818 / 2020 0.96913 / 2021 0.99056), seed std 0.00011. Gain vs parent -0.00083 (per fold 2019 -0.00028, 2020 -0.00391, 2021 +0.00170); noise threshold 0.00024.
Runtime 53.1 min on IDUN idun-03-08 | 16 cpus | job 25821580; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.991, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.988, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.974, Vinje_G3 0.946, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.987, Vesle Kjela_G1 0.987

**Status.** Member only: per-plant models with the E0103 regularisation; 2021 0.99056 (best single year so far) but 2020 0.96913.
