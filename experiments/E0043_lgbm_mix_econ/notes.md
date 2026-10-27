# E0043 lgbm_mix_econ

**Hypothesis.** As E0042, plus the run, rolling and daily margin features of econ computed over the a = 0.6 mix threshold, so start/stop economics use the threshold Vinje actually follows.

**Change vs parent (E0018).** add feature groups mix (4) and mix_econ (13)

**Result.** dev CV 0.97875 (2019 0.98514 / 2020 0.96701 / 2021 0.98409), seed std 0.00057. Gain vs parent +0.00017 (per fold 2019 +0.00001, 2020 -0.00139, 2021 +0.00189); noise threshold 0.00115.
Holdout 2022: 0.98603.
Runtime 14.0 min on IDUN idun-03-13 | 16 cpus | job 25803106; 105 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.977, Tokke_G1 0.980, Tokke_G2 0.981, Tokke_G3 0.983, Tokke_G4 0.981, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.984, Vinje_G2 0.978, Vinje_G3 0.954, Haukeli_G1 0.921, Songa_G1 0.993, Kjela_G1 0.979, Vesle Kjela_G1 0.989

**Status.** Dropped: +0.0002, noise.
