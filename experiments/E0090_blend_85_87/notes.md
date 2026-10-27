# E0090 blend_85_87

**Hypothesis.** As E0088 with the better LightGBM member E0085 (lr 0.025) in place of E0070.

**Change vs parent (E0088).** plain logit average of E0085 + E0087

**Result.** dev CV 0.98386 (2019 0.98819 / 2020 0.97420 / 2021 0.98917). Gain vs parent +0.00006 (per fold 2019 -0.00002, 2020 +0.00016, 2021 +0.00003); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.981, Vinje_G3 0.954, Haukeli_G1 0.934, Songa_G1 0.996, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Equal to E0088 (+0.00003). Swapping E0070 for E0085 in the blend changes nothing measurable. Keep as alternative if E0085 replaces E0070.
