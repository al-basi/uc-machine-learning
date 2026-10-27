# E0065 blend_lgb60_xgb50

**Hypothesis.** E0060 (LightGBM, E0046 features + Haukeli econ, lr 0.05) and E0050 (XGBoost, E0046 features) are each about equal to or slightly above E0046 and make partly different errors (E0056 showed a plain LGBM+XGB average helps mainly 2020). Their plain logit average should beat E0046's seed-averaged predictions by more than the noise threshold.

**Change vs parent (E0046).** plain logit average of E0060 + E0050 (LOFO-fitted weights reported next to it)

**Result.** dev CV 0.98247 (2019 0.98722 / 2020 0.97155 / 2021 0.98865). Gain vs parent +0.00130 (per fold 2019 +0.00021, 2020 +0.00341, 2021 +0.00028); noise threshold 0.00101.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.984, Vinje_G2 0.979, Vinje_G3 0.951, Haukeli_G1 0.925, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.988

**Status.** Below noise: plain average 0.98274 vs E0046 seed-averaged 0.98191; 2019 -0.0003, 2020 +0.0032, 2021 -0.0005. The 2020 fold is very seed-sensitive: E0046 seeds 0-2 vs 3-5 averaged give 0.96929 vs 0.97151 in 2020 (6-seed average 0.98233 overall), so the 2020 gain is not reliable.
