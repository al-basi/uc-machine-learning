# E0144 blend_138_139

**Hypothesis.** The E0133 blend with both members given the MILP schedule features (E0138, E0139).

**Change vs parent (E0133).** plain logit average of E0138 + E0139

**Result.** dev CV 0.98708 (2019 0.98901 / 2020 0.98306 / 2021 0.98917). Gain vs parent +0.00275 (per fold 2019 +0.00077, 2020 +0.00774, 2021 -0.00025); noise threshold 0.00020.
Holdout 2022: 0.98928.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.991, Tokke_G2 0.989, Tokke_G3 0.992, Tokke_G4 0.989, Lio_G1 0.987, Byrte_G1 0.999, Vinje_G1 0.988, Vinje_G2 0.981, Vinje_G3 0.956, Haukeli_G1 0.951, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Overfit by rule: dev +0.0026 but holdout -0.00036 vs E0133. Loss concentrated on Haukeli, also visible in dev 2021.
