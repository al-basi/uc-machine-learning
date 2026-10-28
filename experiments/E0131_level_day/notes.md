# E0131 level_day

**Hypothesis.** The weekly stage-1 level misses level changes within the week (inflow and price regime shifts between days); a daily stage-1 ON fraction gives the hourly model a per-day level.

**Change vs parent (E0106).** E0106 with level_day true (extra column level_zd)

**Result.** dev CV 0.98337 (2019 0.98723 / 2020 0.97510 / 2021 0.98779), seed std 0.00003. Gain vs parent -0.00017 (per fold 2019 -0.00017, 2020 +0.00030, 2021 -0.00064); noise threshold 0.00020.
Runtime 44.3 min on IDUN idun-03-09 | 16 cpus | job 25823012; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.982, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.939, Songa_G1 0.995, Kjela_G1 0.978, Vesle Kjela_G1 0.984

**Status.** Dropped: the daily stage-1 level does not help (0.98337 vs 0.98354).
