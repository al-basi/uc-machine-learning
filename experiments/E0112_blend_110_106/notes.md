# E0112 blend_110_106

**Hypothesis.** The more regularised LightGBM E0110 (best 2020 so far) in place of E0103 improves the level blend E0108.

**Change vs parent (E0108).** plain logit average of E0110 + E0106 (E0110 replaces E0103)

**Result.** dev CV 0.98426 (2019 0.98835 / 2020 0.97495 / 2021 0.98949). Gain vs parent +0.00016 (per fold 2019 +0.00008, 2020 +0.00036, 2021 +0.00003); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.935, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.988

**Status.** Noise vs E0108 (+0.00008).
