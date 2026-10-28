# E0098 lgbm70_spill

**Hypothesis.** Spill pressure (hours the plant must run so that the intake does not overflow, room in the outlet, and per-reservoir overflow share) is a weekly-level driver that trees cannot build from start storage and mean inflow alone.

**Change vs parent (E0070).** E0070 + spill (3 per-unit + 12 per-reservoir features)

**Result.** dev CV 0.98302 (2019 0.98868 / 2020 0.97156 / 2021 0.98881), seed std 0.00029. Gain vs parent -0.00002 (per fold 2019 +0.00031, 2020 -0.00059, 2021 +0.00022); noise threshold 0.00058.
Runtime 29.1 min on IDUN idun-03-10 | 16 cpus | job 25812489; 195 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.991, Tokke_G2 0.985, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.952, Haukeli_G1 0.927, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.991

**Status.** Noise: 0.98302 vs E0070 0.98304. Helps 2019/2021 a little, costs 2020 (seed spread in 2020 0.9709-0.9724).
