# E0137 level_cross_reg

**Hypothesis.** With 14 more level columns the stage-2 trees can fit year-specific cross-unit patterns; the stronger regularisation that was near threshold on E0103 (E0110, +0.00019) may pay off here.

**Change vs parent (E0132).** E0132 with min_data_in_leaf 2000 -> 5000, lambda_l2 10 -> 30

**Result.** dev CV 0.98428 (2019 0.98755 / 2020 0.97651 / 2021 0.98879), seed std 0.00004. Gain vs parent +0.00006 (per fold 2019 +0.00001, 2020 -0.00006, 2021 +0.00023); noise threshold 0.00029.
Runtime 30.8 min on IDUN idun-04-02 | 16 cpus | job 25823820; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.992, Tokke_G4 0.988, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.980, Vinje_G3 0.956, Haukeli_G1 0.942, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.986

**Status.** Noise: stronger regularisation on the cross-unit level model (+0.00006).
