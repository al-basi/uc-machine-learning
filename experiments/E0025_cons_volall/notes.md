# E0025 cons_volall

**Hypothesis.** Round 4 of forward selection: add vol_all on top of base + wv_all + econ + constraints.

**Change vs parent (E0018).** add feature group vol_all to E0018

**Result.** dev CV 0.97874 (2019 0.98558 / 2020 0.96921 / 2021 0.98144), seed std 0.00010. Gain vs parent +0.00017 (per fold 2019 +0.00045, 2020 +0.00081, 2021 -0.00075); noise threshold 0.00109.
Runtime 21.4 min on IDUN idun-04-02 | 16 cpus | job 25802265; 103 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.981, Tokke_G2 0.981, Tokke_G3 0.983, Tokke_G4 0.980, Lio_G1 0.980, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.954, Haukeli_G1 0.913, Songa_G1 0.994, Kjela_G1 0.980, Vesle Kjela_G1 0.991

**Status.** dropped: +0.0002, below the noise threshold 0.0011.
