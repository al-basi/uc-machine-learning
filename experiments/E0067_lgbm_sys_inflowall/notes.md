# E0067 lgbm_sys_inflowall

**Hypothesis.** Greedy round 5 on E0046: weekly inflow of all reservoirs (inflow_all) re-tested on the new parent.

**Change vs parent (E0046).** add feature group inflow_all (18)

**Result.** dev CV 0.98168 (2019 0.98767 / 2020 0.96964 / 2021 0.98772), seed std 0.00048. Gain vs parent +0.00051 (per fold 2019 +0.00066, 2020 +0.00151, 2021 -0.00065); noise threshold 0.00101.
Runtime 9.0 min on IDUN idun-05-35 | 16 cpus | job 25804281; 140 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.921, Songa_G1 0.995, Kjela_G1 0.985, Vesle Kjela_G1 0.988

**Status.** Greedy round 5 on E0046: below the noise threshold 0.00098 (E0046 6-seed std 0.00049). Candidate ingredient for the combination test E0069/E0070.
