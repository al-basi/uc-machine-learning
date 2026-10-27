# E0026 cons_priceshape

**Hypothesis.** Round 4 of forward selection: add price_shape on top of base + wv_all + econ + constraints.

**Change vs parent (E0018).** add feature group price_shape to E0018

**Result.** dev CV 0.97946 (2019 0.98556 / 2020 0.96955 / 2021 0.98328), seed std 0.00032. Gain vs parent +0.00089 (per fold 2019 +0.00043, 2020 +0.00115, 2021 +0.00109); noise threshold 0.00109.
Runtime 10.7 min on IDUN idun-03-07 | 16 cpus | job 25802266; 97 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.982, Tokke_G2 0.982, Tokke_G3 0.984, Tokke_G4 0.981, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.977, Vinje_G3 0.958, Haukeli_G1 0.921, Songa_G1 0.993, Kjela_G1 0.978, Vesle Kjela_G1 0.990

**Status.** dropped: +0.0009, below the noise threshold 0.0011 (all folds positive). Candidate for a later combined test.
