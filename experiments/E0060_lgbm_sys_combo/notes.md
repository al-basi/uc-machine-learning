# E0060 lgbm_sys_combo

**Hypothesis.** Two small changes that were each positive but below the noise threshold (E0048 Haukeli system econ +0.0006, E0049 lr 0.05 / 900 rounds +0.0006 in all folds) are independent (features vs optimisation) and should add up.

**Change vs parent (E0046).** add sys_econ_hv (13) + learning_rate 0.05, 900 rounds

**Result.** dev CV 0.98200 (2019 0.98718 / 2020 0.97048 / 2021 0.98835), seed std 0.00033. Gain vs parent +0.00083 (per fold 2019 +0.00017, 2020 +0.00235, 2021 -0.00003); noise threshold 0.00101.
Holdout 2022: 0.98811.
Runtime 29.5 min on IDUN idun-05-35 | 16 cpus | job 25803896; 135 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.952, Haukeli_G1 0.923, Songa_G1 0.995, Kjela_G1 0.981, Vesle Kjela_G1 0.988

**Status.** Below noise: +0.0008 vs E0046 on the same seeds (2019 +0.0002, 2020 +0.0023, 2021 -0.0000); threshold 0.0010 (E0046 6-seed std 0.00049, E0063). Not accepted. The holdout was computed by the old --holdout default and is not used.
