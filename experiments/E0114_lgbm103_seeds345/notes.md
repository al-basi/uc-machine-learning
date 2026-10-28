# E0114 lgbm103_seeds345

**Hypothesis.** Seed measurement; averaged with E0103 it shows whether 6 seeds beat 3 for the final model.

**Change vs parent (E0103).** identical to E0103, seeds [3, 4, 5]

**Result.** dev CV 0.98330 (2019 0.98841 / 2020 0.97277 / 2021 0.98872), seed std 0.00021. Gain vs parent -0.00015 (per fold 2019 -0.00005, 2020 -0.00027, 2021 -0.00014); noise threshold 0.00042.
Runtime 38.4 min on IDUN idun-05-28 | 16 cpus | job 25819310; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.989

**Status.** Seed measurement for E0103 (seeds 3-5): 0.98330.
