# E0108 blend_103_106

**Hypothesis.** Both blend members with the E0103 regularisation (E0103 LightGBM, E0106 level model) improve the level blend.

**Change vs parent (E0088).** plain logit average of E0103 + E0106

**Result.** dev CV 0.98411 (2019 0.98827 / 2020 0.97459 / 2021 0.98946). Gain vs parent +0.00031 (per fold 2019 +0.00006, 2020 +0.00055, 2021 +0.00031); noise threshold 0.00020.
Holdout 2022: 0.98954.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.935, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Valid best candidate: dev +0.00021 vs E0088 (3/3 folds), holdout 0.98954, audits E0103 0.536 / E0106 0.466, notebook verified (92.5 min, 18.4 GB).
