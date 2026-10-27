# E0056 blend_lgb_xgb_sys

**Hypothesis.** As in E0037 (on the E0018 features), LightGBM and XGBoost on the same features make partly different errors; their plain logit average reduces variance. Members E0046 (LightGBM) and E0050 (XGBoost), same E0046 features.

**Change vs parent (E0046).** plain logit average of E0046 + E0050 (LOFO-fitted weights reported next to it)

**Result.** dev CV 0.98187 (2019 0.98717 / 2020 0.96969 / 2021 0.98876). Gain vs parent +0.00070 (per fold 2019 +0.00016, 2020 +0.00155, 2021 +0.00038); noise threshold 0.00101.
Holdout 2022: 0.98817.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.920, Songa_G1 0.995, Kjela_G1 0.981, Vesle Kjela_G1 0.989

**Status.** Borderline: plain logit average 0.98258 vs E0046's seed-averaged OOF 0.98191 (+0.0007, threshold 0.0010); 2019 -0.0003, 2020 +0.0025, 2021 -0.0003. LOFO-fitted weights are worse (0.98187), so plain average is used. Holdout 0.98817 (E0046 0.98797). The gain is regime robustness (2020) rather than a mean gain.
