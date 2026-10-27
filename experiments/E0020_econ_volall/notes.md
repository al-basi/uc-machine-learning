# E0020 econ_volall

**Hypothesis.** Round 3 of forward selection: add vol_all on top of base + wv_all + econ.

**Change vs parent (E0012).** add feature group vol_all to E0012

**Result.** dev CV 0.97788 (2019 0.98609 / 2020 0.96874 / 2021 0.97880), seed std 0.00070. Gain vs parent +0.00120 (per fold 2019 +0.00107, 2020 +0.00265, 2021 -0.00012); noise threshold 0.00140.
Runtime 10.3 min on IDUN idun-04-02 | 16 cpus | job 25801995; 89 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.975, Tokke_G1 0.981, Tokke_G2 0.981, Tokke_G3 0.983, Tokke_G4 0.979, Lio_G1 0.964, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.954, Haukeli_G1 0.918, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.992

**Status.** dropped in round 3 (smaller gain than E0018 constraints); re-tested on top of E0018 in round 4.
