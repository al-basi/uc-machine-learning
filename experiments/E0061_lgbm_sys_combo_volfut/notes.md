# E0061 lgbm_sys_combo_volfut

**Hypothesis.** Within-week storage (E0058 +0.0008 on E0046) adds to the E0060 combination; flagged uses_future_volume.

**Change vs parent (E0060).** add feature group volume_future (8, uses_future_volume=true)

**Result.** dev CV 0.98218 (2019 0.98748 / 2020 0.97089 / 2021 0.98817), seed std 0.00014. Gain vs parent +0.00018 (per fold 2019 +0.00030, 2020 +0.00040, 2021 -0.00018); noise threshold 0.00066.
Holdout 2022: 0.98828.
Runtime 33.6 min on IDUN idun-05-35 | 16 cpus | job 25803897; 143 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.950, Haukeli_G1 0.927, Songa_G1 0.996, Kjela_G1 0.981, Vesle Kjela_G1 0.989

**Status.** Below noise: +0.0002 vs E0060. uses_future_volume = true. Holdout computed by the old default, not used.
