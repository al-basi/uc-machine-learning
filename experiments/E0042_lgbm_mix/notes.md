# E0042 lgbm_mix

**Hypothesis.** Vinje and Haukeli decisions follow a threshold between the intake and the outlet end water value: price minus 0.4 wv_in + 0.6 wv_out has single-feature AUC 0.963 for Vinje_G1 (0.760 intake, 0.880 outlet), Haukeli peaks at a = 0.3 (0.889 vs 0.853). Trees cannot form this linear combination from the separate margins.

**Change vs parent (E0018).** add feature group mix (4 features: margins over (1-a) wv_in + a wv_out, a = 0.2/0.4/0.6/0.8)

**Result.** dev CV 0.97812 (2019 0.98515 / 2020 0.96530 / 2021 0.98392), seed std 0.00013. Gain vs parent -0.00045 (per fold 2019 +0.00002, 2020 -0.00310, 2021 +0.00173); noise threshold 0.00109.
Holdout 2022: 0.98581.
Runtime 10.2 min on IDUN idun-05-35 | 16 cpus | job 25803105; 92 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.981, Tokke_G2 0.981, Tokke_G3 0.984, Tokke_G4 0.980, Lio_G1 0.984, Byrte_G1 0.997, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.952, Haukeli_G1 0.916, Songa_G1 0.993, Kjela_G1 0.980, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.0005 vs E0018. The intake-outlet mixes help 2021 but hurt 2020; for Vinje the outlet margin plus intake margin already let trees approximate the mix.
