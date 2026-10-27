# E0088 blend_70_87

**Hypothesis.** E0087 (two-stage level model) is better than E0070 in 2020 and worse in 2019/2021; their errors differ, so a plain logit average may keep the 2020 gain without the losses.

**Change vs parent (E0070).** plain logit average of E0070 + E0087 (LOFO-fitted weights reported next to it)

**Result.** dev CV 0.98380 (2019 0.98821 / 2020 0.97405 / 2021 0.98914). Gain vs parent +0.00076 (per fold 2019 -0.00016, 2020 +0.00189, 2021 +0.00055); noise threshold 0.00023.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.933, Songa_G1 0.996, Kjela_G1 0.983, Vesle Kjela_G1 0.987

**Status.** Passes on dev: plain logit average of E0070 + E0087 = 0.98419 vs E0070 seed-averaged OOF 0.98337 (+0.0008, threshold 0.0002); 2019 -0.0003, 2020 +0.0025, 2021 +0.0003 (2/3 folds). LOFO weights 0.98380 (worse than plain). Gain mostly from 2020; holdout 2022 decides. Pending: E0087 holdout + full fit.
