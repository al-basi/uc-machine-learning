# E0093 lgbm70_level_rank

**Hypothesis.** Linking the predicted weekly ON fraction to the price rank of each hour (is this hour among the predicted number of most expensive hours?) turns the level into hour timing, which may remove the 2019/2021 losses of E0087.

**Change vs parent (E0087).** E0087 with level_rank true (feature level_rank_m = price rank in week - (1 - stage-1 ON fraction))

**Result.** dev CV 0.98331 (2019 0.98726 / 2020 0.97479 / 2021 0.98788), seed std 0.00007. Gain vs parent -0.00003 (per fold 2019 -0.00006, 2020 +0.00011, 2021 -0.00012); noise threshold 0.00020.
Runtime 26.0 min on IDUN idun-04-01 | 16 cpus | job 25808438; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.981, Byrte_G1 0.997, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.937, Songa_G1 0.996, Kjela_G1 0.980, Vesle Kjela_G1 0.986

**Status.** Noise vs E0087 (-0.00003). The level-model family is exhausted: feature, offset and rank coupling all give the same 2020-only gain.
