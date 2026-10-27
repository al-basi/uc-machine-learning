# E0047 lgbm_sys_only

**Hypothesis.** Ablation of E0046: E0042 (mix alone) was -0.0005, so the gain may come from the Totak-Vinjevatn system thresholds alone; fewer features would then be better.

**Change vs parent (E0018).** add feature groups sys (4) and sys_econ (13) only (no mix)

**Result.** dev CV 0.98099 (2019 0.98673 / 2020 0.96834 / 2021 0.98791), seed std 0.00042. Gain vs parent +0.00242 (per fold 2019 +0.00160, 2020 -0.00006, 2021 +0.00572); noise threshold 0.00109.
Holdout 2022: 0.98795.
Runtime 10.9 min on IDUN idun-05-34 | 16 cpus | job 25803249; 105 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.984, Vinje_G2 0.979, Vinje_G3 0.954, Haukeli_G1 0.905, Songa_G1 0.995, Kjela_G1 0.980, Vesle Kjela_G1 0.991

**Status.** Ablation of E0046: without the mix groups dev CV is 0.98099 (-0.0002 vs E0046, within noise). The Totak-Vinjevatn system thresholds carry the gain; E0046 stays the reference because it is the verified, submitted model.
