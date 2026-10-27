# E0027 capacity

**Hypothesis.** With 76 features the 400-round lr 0.1 model may underfit; halving the learning rate, tripling the rounds and doubling the leaves tests whether capacity is the bottleneck before an Optuna study.

**Change vs parent (E0018).** model capacity: lr 0.05, 1200 rounds, 255 leaves (features as E0018)

**Result.** dev CV 0.97937 (2019 0.98566 / 2020 0.97109 / 2021 0.98136), seed std 0.00019. Gain vs parent +0.00080 (per fold 2019 +0.00053, 2020 +0.00269, 2021 -0.00083); noise threshold 0.00109.
Runtime 34.8 min on IDUN idun-03-07 | 16 cpus | job 25802267; 88 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.981, Tokke_G2 0.979, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.980, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.976, Vinje_G3 0.956, Haukeli_G1 0.919, Songa_G1 0.993, Kjela_G1 0.979, Vesle Kjela_G1 0.991

**Status.** dropped: +0.0008 vs E0018 (2019 +0.0005, 2020 +0.0027, 2021 -0.0008), below the 0.0011 threshold. Seed std falls to 0.00019 (from 0.00055): lower learning rate mostly reduces variance. Informs the Optuna search space.
