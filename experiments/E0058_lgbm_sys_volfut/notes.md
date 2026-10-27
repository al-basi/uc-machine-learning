# E0058 lgbm_sys_volfut

**Hypothesis.** Within-week realised storage (flagged uses_future_volume) was +0.00105 on E0018; weekly level is now the main error (true weekly ON count would give 0.9936), and storage change over the week measures how much water was released.

**Change vs parent (E0046).** add feature group volume_future (8, uses_future_volume=true)

**Result.** dev CV 0.98201 (2019 0.98741 / 2020 0.97068 / 2021 0.98795), seed std 0.00027. Gain vs parent +0.00084 (per fold 2019 +0.00040, 2020 +0.00254, 2021 -0.00042); noise threshold 0.00101.
Holdout 2022: 0.98827.
Runtime 17.9 min on IDUN idun-03-11 | 16 cpus | job 25803470; 130 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.952, Haukeli_G1 0.928, Songa_G1 0.996, Kjela_G1 0.982, Vesle Kjela_G1 0.989

**Status.** Below noise: +0.0008 (2019 +, 2020 +, 2021 -). uses_future_volume = true. Ablation for the report: within-week storage adds less than 0.001 on top of the E0046 features.
