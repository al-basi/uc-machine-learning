# E0066 lgbm_sys_volall

**Hypothesis.** Greedy round 5 on E0046: start storage of all reservoirs (vol_all, +0.0011/+0.0012 in rounds 2-3, +0.0002 in round 4) re-tested on the new parent.

**Change vs parent (E0046).** add feature group vol_all (15)

**Result.** dev CV 0.98209 (2019 0.98799 / 2020 0.97014 / 2021 0.98815), seed std 0.00036. Gain vs parent +0.00092 (per fold 2019 +0.00098, 2020 +0.00200, 2021 -0.00022); noise threshold 0.00101.
Runtime 8.0 min on IDUN idun-05-35 | 16 cpus | job 25804280; 137 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.978, Vinje_G3 0.950, Haukeli_G1 0.925, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.991

**Status.** Greedy round 5 on E0046: below the noise threshold 0.00098 (E0046 6-seed std 0.00049). Candidate ingredient for the combination test E0069/E0070.
