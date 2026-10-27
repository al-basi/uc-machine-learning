# E0082 catboost70

**Hypothesis.** CatBoost on the E0070 features as the least correlated third tree family for a three-family blend (E0071 logit correlation with LightGBM 0.971).

**Change vs parent (E0071).** features: E0046 groups -> E0070 groups

**Result.** dev CV 0.97908 (2019 0.98590 / 2020 0.96859 / 2021 0.98276), seed std 0.00075. Gain vs parent +0.00150 (per fold 2019 +0.00108, 2020 +0.00328, 2021 +0.00013); noise threshold 0.00150.
Runtime 5.6 min on IDUN idun-07-05 | 8 cpus | job 25806458; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.987, Tokke_G2 0.984, Tokke_G3 0.989, Tokke_G4 0.983, Lio_G1 0.969, Byrte_G1 0.996, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.953, Haukeli_G1 0.923, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.986

**Status.** Dropped as a model: 0.97908 (+0.0015 vs E0071, threshold 0.0015 from its seed std 0.00075). CatBoost stays 0.004 below LightGBM on these features.
