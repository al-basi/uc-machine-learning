# E0053 seqnn_sys

**Hypothesis.** The system thresholds (Totak-Vinjevatn, Vatjern-Vinjevatn, Hogga cascade) gave LightGBM +0.0026 (E0046); the NN should gain from them as direct inputs too.

**Change vs parent (E0044).** channels_version 3 -> 4 (adds 10 system-threshold channels)

**Result.** dev CV 0.97002 (2019 0.98191 / 2020 0.95275 / 2021 0.97539), seed std 0.00151. Gain vs parent +0.00213 (per fold 2019 +0.00207, 2020 +0.00482, 2021 -0.00049); noise threshold 0.00341.
Holdout 2022: 0.98299.
Runtime 4.1 min on IDUN idun-06-05 | 8 cpus | job 25803302 | device cuda; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.966, Tokke_G1 0.986, Tokke_G2 0.985, Tokke_G3 0.987, Tokke_G4 0.985, Lio_G1 0.956, Byrte_G1 0.988, Vinje_G1 0.977, Vinje_G2 0.972, Vinje_G3 0.957, Haukeli_G1 0.901, Songa_G1 0.991, Kjela_G1 0.975, Vesle Kjela_G1 0.982

**Status.** Within noise: +0.0021 vs E0044 (threshold 0.0030). The NN line keeps improving slowly (E0030 0.9597 -> E0053 0.9700) but stays 0.011 below LightGBM.
