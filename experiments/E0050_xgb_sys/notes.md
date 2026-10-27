# E0050 xgb_sys

**Hypothesis.** XGBoost on the E0046 features as the second tree model for a blend (E0029 equalled LightGBM on the E0018 features).

**Change vs parent (E0029).** features: E0018 groups -> E0046 groups (+ mix, mix_econ, sys, sys_econ)

**Result.** dev CV 0.98128 (2019 0.98596 / 2020 0.97078 / 2021 0.98710), seed std 0.00018. Gain vs parent +0.00255 (per fold 2019 +0.00146, 2020 +0.00150, 2021 +0.00469); noise threshold 0.00036.
Holdout 2022: 0.98758.
Runtime 21.8 min on IDUN idun-03-05 | 16 cpus | job 25803252; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.988, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.980, Byrte_G1 0.997, Vinje_G1 0.982, Vinje_G2 0.976, Vinje_G3 0.950, Haukeli_G1 0.928, Songa_G1 0.993, Kjela_G1 0.980, Vesle Kjela_G1 0.987

**Status.** Diverse second model: XGBoost on the E0046 features, dev 0.98128 (= LightGBM E0046 0.98117), +0.0026 vs E0029, seed std 0.00018, holdout 0.98758. Candidate for the blend and as the second, different-family final candidate.
