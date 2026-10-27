# E0040 prehist

**Hypothesis.** AUC is lowest on day 0 of the horizon (0.976 vs 0.983 on day 6). SHOP's initial unit status comes from the previous day, which depends on the prices just before the start. Margins of the 24 h before the start over the start water values (intake and outlet) approximate that status. Past data only.

**Change vs parent (E0018).** add feature group prehist (10 features)

**Result.** dev CV 0.97882 (2019 0.98521 / 2020 0.96886 / 2021 0.98239), seed std 0.00058. Gain vs parent +0.00025 (per fold 2019 +0.00008, 2020 +0.00046, 2021 +0.00020); noise threshold 0.00116.
Holdout 2022: 0.98568.
Runtime 13.3 min on IDUN idun-03-13 | 16 cpus | job 25802976; 98 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.981, Tokke_G2 0.982, Tokke_G3 0.984, Tokke_G4 0.981, Lio_G1 0.980, Byrte_G1 0.998, Vinje_G1 0.980, Vinje_G2 0.976, Vinje_G3 0.954, Haukeli_G1 0.918, Songa_G1 0.992, Kjela_G1 0.978, Vesle Kjela_G1 0.991

**Status.** Dropped: +0.00025 vs E0018 (positive in all 3 folds but each < 0.0005), below the noise threshold 0.0012. The previous day's prices add little; the day-0 weakness stays.
