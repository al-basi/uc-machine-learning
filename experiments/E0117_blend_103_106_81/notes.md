# E0117 blend_103_106_81

**Hypothesis.** XGBoost E0081 as a third member adds library diversity to E0108.

**Change vs parent (E0108).** plain logit average of E0103 + E0106 + E0081

**Result.** dev CV 0.98408 (2019 0.98826 / 2020 0.97459 / 2021 0.98940). Gain vs parent -0.00002 (per fold 2019 -0.00001, 2020 +0.00000, 2021 -0.00006); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.955, Haukeli_G1 0.935, Songa_G1 0.997, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Noise (-0.0001 vs E0108).
