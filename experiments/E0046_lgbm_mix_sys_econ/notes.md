# E0046 lgbm_mix_sys_econ

**Hypothesis.** As E0045, with the econ run / rolling / daily features also over the mixed thresholds (intake-outlet a = 0.6 and Totak-Vinjevatn 0.35/0.65), so start/stop economics use the thresholds the units follow.

**Change vs parent (E0018).** add feature groups mix (4), mix_econ (13), sys (4), sys_econ (13)

**Result.** dev CV 0.98117 (2019 0.98701 / 2020 0.96814 / 2021 0.98838), seed std 0.00051. Gain vs parent +0.00260 (per fold 2019 +0.00188, 2020 -0.00026, 2021 +0.00619); noise threshold 0.00109.
Holdout 2022: 0.98797.
Runtime 15.4 min on IDUN idun-04-03 | 16 cpus | job 25803134; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.918, Songa_G1 0.995, Kjela_G1 0.982, Vesle Kjela_G1 0.989

**Status.** Candidate. +0.0026 vs E0018 (threshold 0.0010), positive in 2019 and 2021, -0.0003 in 2020; holdout 2022 0.98797 (E0018 0.98570). Tokke gains most (OOF +0.006 to +0.008 per unit, holdout +0.003 to +0.007): Vinjevatn is tiny, so Tokke's threshold mixes Totak's and Vinjevatn's water value. Pending: label shuffle, notebook reproduction.
