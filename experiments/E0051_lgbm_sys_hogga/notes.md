# E0051 lgbm_sys_hogga

**Hypothesis.** Hogga (intake Bandak, fed by Tokke) follows a cascade threshold 0.6 Bandak + 0.2 Vinjevatn + 0.2 Totak (single-feature AUC 0.890 vs 0.863 for Bandak alone, 2015-2018 only).

**Change vs parent (E0046).** add feature group sys_hogga (14)

**Result.** dev CV 0.98125 (2019 0.98671 / 2020 0.96924 / 2021 0.98778), seed std 0.00058. Gain vs parent +0.00007 (per fold 2019 -0.00030, 2020 +0.00111, 2021 -0.00059); noise threshold 0.00116.
Holdout 2022: 0.98814.
Runtime 18.5 min on IDUN idun-03-13 | 16 cpus | job 25803281; 136 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.952, Haukeli_G1 0.919, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.989

**Status.** Dropped: +0.0001 vs E0046, noise. Hogga's cascade threshold adds nothing beyond the existing margins.
