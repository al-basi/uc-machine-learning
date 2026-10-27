# E0049 lgbm_sys_capacity

**Hypothesis.** With more informative features the model may support lower learning rate and more rounds (E0027 on E0018 gave +0.0008).

**Change vs parent (E0046).** learning_rate 0.1 -> 0.05, num_boost_round 400 -> 900

**Result.** dev CV 0.98173 (2019 0.98726 / 2020 0.96915 / 2021 0.98878), seed std 0.00027. Gain vs parent +0.00056 (per fold 2019 +0.00025, 2020 +0.00101, 2021 +0.00040); noise threshold 0.00101.
Holdout 2022: 0.98813.
Runtime 38.7 min on IDUN idun-04-03 | 16 cpus | job 25803251; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.951, Haukeli_G1 0.920, Songa_G1 0.995, Kjela_G1 0.982, Vesle Kjela_G1 0.989

**Status.** Below noise: +0.0006 vs E0046 (threshold 0.0010) but positive in all three folds; seed std drops to 0.00027. Lower learning rate is a robust small gain; keep in mind for the final model.
