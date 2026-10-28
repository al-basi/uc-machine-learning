# E0120 lgbm103_recency

**Hypothesis.** Unit behaviour drifts over the years (Haukeli ON share 0.87 in 2015 to 0.14 in 2022 as the Vatjern-Vinjevatn water value order flips), so later years should weigh more for the 2023-2024 test years. Dropping old years hurt (E0062); a soft linear recency weight keeps their data. Dev CV is only a partial test (the 2019 fold trains on later years); the 2022 holdout is the real one.

**Change vs parent (E0103).** E0103 with recency_weight 2.0 (row weight 1 + 2 x case index / 2922: 2015 weight 1, 2022 weight 3)

**Result.** dev CV 0.98302 (2019 0.98837 / 2020 0.97224 / 2021 0.98845), seed std 0.00036. Gain vs parent -0.00043 (per fold 2019 -0.00008, 2020 -0.00080, 2021 -0.00041); noise threshold 0.00071.
Runtime 31.1 min on IDUN idun-04-01 | 16 cpus | job 25820731; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.985, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.979, Vinje_G3 0.953, Haukeli_G1 0.931, Songa_G1 0.997, Kjela_G1 0.984, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.0004 vs E0103, worst in 2020. Weighting later years pulls the model toward 2021-2022 behaviour, which hurts the earlier validation years; the dev folds cannot reward recency weighting.
