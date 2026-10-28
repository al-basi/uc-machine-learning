# E0118 lgbm103_lphk

**Hypothesis.** Haukeli is the costliest unit (oracle +0.0049, +0.0089 in 2020) and discharges into the tiny Vinjevatn, where it competes with Vinje; an LP of the Totak-Vinje-Haukeli-Vinjevatn-Tokke cascade (E0083 left Haukeli out) gives the coupled dispatch as a feature.

**Change vs parent (E0103).** E0103 + lp_hk (8 features of the LP with Haukeli)

**Result.** dev CV 0.98346 (2019 0.98851 / 2020 0.97290 / 2021 0.98898), seed std 0.00020. Gain vs parent +0.00001 (per fold 2019 +0.00006, 2020 -0.00013, 2021 +0.00012); noise threshold 0.00041.
Runtime 29.6 min on IDUN idun-03-15 | 16 cpus | job 25820070; 185 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.935, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Noise vs E0103. The LP dispatch (with or without Haukeli) carries no information the trees do not already have from the threshold margins.
