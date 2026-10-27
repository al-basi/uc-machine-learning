# E0085 lgbm70_lr025

**Hypothesis.** Halving the learning rate helped twice (E0049 lr 0.1 -> 0.05: +0.0006 in all folds, much lower seed variance). Another halving with doubled rounds may still help.

**Change vs parent (E0070).** learning_rate 0.05 -> 0.025, rounds 900 -> 1800

**Result.** dev CV 0.98331 (2019 0.98844 / 2020 0.97265 / 2021 0.98884), seed std 0.00010. Gain vs parent +0.00027 (per fold 2019 +0.00007, 2020 +0.00049, 2021 +0.00025); noise threshold 0.00023.
Runtime 56.5 min on IDUN idun-03-11 | 16 cpus | job 25806747; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.927, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.989

**Status.** Passes dev, barely: 0.98331 vs E0070 0.98304 (+0.00027, threshold 0.0002), positive in all folds (2019 +0.00007, 2020 +0.0005, 2021 +0.00025); seed std 0.0001. Training time doubles (notebook ~70 min, within budget). Pending: holdout 2022, full fit, notebook.
