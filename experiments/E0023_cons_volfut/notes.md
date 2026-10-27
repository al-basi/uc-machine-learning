# E0023 cons_volfut

**Hypothesis.** Round 4 of forward selection: add volume_future on top of base + wv_all + econ + constraints.

**Change vs parent (E0018).** add feature group volume_future to E0018

**Result.** dev CV 0.97962 (2019 0.98557 / 2020 0.97006 / 2021 0.98325), seed std 0.00049. Gain vs parent +0.00105 (per fold 2019 +0.00044, 2020 +0.00166, 2021 +0.00106); noise threshold 0.00109.
Runtime 10.6 min on IDUN idun-03-03 | 16 cpus | job 25802263; 96 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.981, Tokke_G2 0.982, Tokke_G3 0.984, Tokke_G4 0.981, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.921, Songa_G1 0.995, Kjela_G1 0.981, Vesle Kjela_G1 0.990

**Status.** dropped: +0.00105 (all folds positive) is just below the noise threshold 0.0011 (2 x parent seed std 0.00055). uses_future_volume = true. Candidate for a later combined test.
