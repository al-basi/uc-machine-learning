# E0126 blend_103_124

**Hypothesis.** The per-plant model ranks hours better within units (2021 0.9906) and the shared E0103 keeps the cross-unit scale; their average keeps both.

**Change vs parent (E0103).** plain logit average of E0103 + E0124

**Result.** dev CV 0.98365 (2019 0.98889 / 2020 0.97237 / 2021 0.98968). Gain vs parent +0.00020 (per fold 2019 +0.00043, 2020 -0.00066, 2021 +0.00082); noise threshold 0.00024.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.987, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.977, Vinje_G3 0.950, Haukeli_G1 0.929, Songa_G1 0.997, Kjela_G1 0.987, Vesle Kjela_G1 0.989

**Status.** Noise vs E0103 (+0.00016).
