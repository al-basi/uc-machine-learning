# E0128 lgbm124_seeds345

**Hypothesis.** Seed measurement: E0127 (E0108 + per-plant) is at the noise threshold (+0.000238 vs 0.00024); 6 seeds of the per-plant member reduce its variance so the blend can be judged.

**Change vs parent (E0124).** identical to E0124, seeds [3, 4, 5]

**Result.** dev CV 0.98243 (2019 0.98820 / 2020 0.96846 / 2021 0.99062), seed std 0.00027. Gain vs parent -0.00019 (per fold 2019 +0.00002, 2020 -0.00067, 2021 +0.00007); noise threshold 0.00054.
Runtime 63.6 min on IDUN idun-05-08 | 16 cpus | job 25822421; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.991, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.988, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.974, Vinje_G3 0.945, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.987, Vesle Kjela_G1 0.987

**Status.** Seed measurement for the per-plant model.
