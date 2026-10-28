# E0121 lgbm103_bin1023

**Hypothesis.** The decisions hinge on the sign of price minus a threshold; finer histogram bins (1023 instead of 255) let splits sit closer to zero margin.

**Change vs parent (E0103).** E0103 with max_bin 255 -> 1023

**Result.** dev CV 0.98285 (2019 0.98832 / 2020 0.97188 / 2021 0.98833), seed std 0.00014. Gain vs parent -0.00061 (per fold 2019 -0.00013, 2020 -0.00116, 2021 -0.00053); noise threshold 0.00028.
Runtime 41.2 min on IDUN idun-03-08 | 16 cpus | job 25821086; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.979, Vinje_G3 0.954, Haukeli_G1 0.926, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.0006 vs E0103; finer bins overfit.
