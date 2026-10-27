# E0048 lgbm_sys_hv

**Hypothesis.** Haukeli (weakest unit) follows 0.5 Vatjern + 0.5 Vinjevatn; econ features over its own system threshold should help it as sys_econ helped Tokke/Vinje.

**Change vs parent (E0046).** add feature group sys_econ_hv (13)

**Result.** dev CV 0.98175 (2019 0.98659 / 2020 0.97089 / 2021 0.98776), seed std 0.00033. Gain vs parent +0.00057 (per fold 2019 -0.00042, 2020 +0.00275, 2021 -0.00061); noise threshold 0.00101.
Holdout 2022: 0.98819.
Runtime 18.9 min on IDUN idun-03-02 | 16 cpus | job 25803250; 135 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.926, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.989

**Status.** Dropped: +0.0006 vs E0046, just below the noise threshold 0.00065, and only 2020 is positive (2019 and 2021 slightly negative). Haukeli's own threshold economics add little beyond the sys margin sys_hv50_m.
