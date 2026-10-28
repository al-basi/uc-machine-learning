# E0119 lgbm106_lvlq

**Hypothesis.** The weekly ON level depends on how many hours sit clearly above a threshold, not only on the weekly mean margin; the 25 and 75 percent weekly quantiles of every feature give stage 1 that spread.

**Change vs parent (E0106).** E0106 with level_quantiles true (stage 1 on weekly mean, q25 and q75 of every feature)

**Result.** dev CV 0.98327 (2019 0.98746 / 2020 0.97436 / 2021 0.98800), seed std 0.00013. Gain vs parent -0.00027 (per fold 2019 +0.00006, 2020 -0.00043, 2021 -0.00043); noise threshold 0.00026.
Runtime 28.3 min on IDUN idun-03-15 | 16 cpus | job 25820476; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.983, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.936, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.985

**Status.** Dropped: -0.0003 vs E0106.
