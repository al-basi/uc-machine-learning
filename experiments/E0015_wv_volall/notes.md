# E0015 wv_volall

**Hypothesis.** Round 2: start storage of all reservoirs (+0.011 alone) on top of wv_all.

**Change vs parent (E0004).** add feature group vol_all to E0004

**Result.** dev CV 0.97337 (2019 0.98517 / 2020 0.95746 / 2021 0.97748), seed std 0.00033. Gain vs parent +0.00136 (per fold 2019 +0.00096, 2020 +0.00267, 2021 +0.00044); noise threshold 0.00156.
Runtime 7.9 min on IDUN idun-04-02 | 16 cpus | job 25801856; 60 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.973, Tokke_G1 0.980, Tokke_G2 0.979, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.963, Byrte_G1 0.994, Vinje_G1 0.978, Vinje_G2 0.972, Vinje_G3 0.949, Haukeli_G1 0.891, Songa_G1 0.994, Kjela_G1 0.980, Vesle Kjela_G1 0.991

**Status.** dropped in round 2 (smaller gain than E0012 econ); the group is re-tested on top of E0012 in round 3.
