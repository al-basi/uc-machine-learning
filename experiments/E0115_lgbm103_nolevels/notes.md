# E0115 lgbm103_nolevels

**Hypothesis.** Raw price and water value levels shift strongly between years (2020 about 9 EUR/MWh, 2022 about 211, 2024 about 50); without them the trees must use the relative features (price minus thresholds, ranks, z-scores), which should transfer better to 2024.

**Change vs parent (E0103).** E0103 with features.drop of the 15 raw level features (price, p_mean_wk, p_std_wk, wve_in, wvs_in, wve_out, wve_<9 groups>)

**Result.** dev CV 0.98088 (2019 0.98774 / 2020 0.96664 / 2021 0.98826), seed std 0.00000. Gain vs parent -0.00257 (per fold 2019 -0.00072, 2020 -0.00639, 2021 -0.00060); noise threshold 0.00024.
Runtime 26.4 min on IDUN idun-03-15 | 16 cpus | job 25819759; 162 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.990, Tokke_G2 0.975, Tokke_G3 0.989, Tokke_G4 0.979, Lio_G1 0.981, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.972, Vinje_G3 0.942, Haukeli_G1 0.933, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.988

**Status.** Dropped: -0.0026, almost all in 2020. The model needs the absolute price and water value levels, most likely to recognise the very low price regime of 2020 (mean about 9 EUR/MWh) where SHOP behaves differently. Regime-invariant features alone are not enough.
