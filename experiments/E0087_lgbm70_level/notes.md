# E0087 lgbm70_level

**Hypothesis.** The remaining error is the weekly ON level per unit; a case-level stage-1 model (weekly ON fraction from weekly feature means, out-of-fold within the training cases) gives the hourly model a better level anchor.

**Change vs parent (E0070).** E0070 with model type lgbm_level (stage-1 weekly level logit as feature level_z)

**Result.** dev CV 0.98334 (2019 0.98732 / 2020 0.97468 / 2021 0.98801), seed std 0.00002. Gain vs parent +0.00030 (per fold 2019 -0.00105, 2020 +0.00253, 2021 -0.00058); noise threshold 0.00023.
Runtime 28.0 min on IDUN idun-03-11 | 16 cpus | job 25806837; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.982, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.936, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.985

**Status.** Dropped. CV 0.98334 (+0.0003 vs E0070) but positive only in 2020 (+0.0025); 2019 -0.0011, 2021 -0.0006. The stage-1 level anchor helps the hard year and costs timing precision in the others. Next: plain logit average with E0070 (E0088).
