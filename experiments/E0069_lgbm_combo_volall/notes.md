# E0069 lgbm_combo_volall

**Hypothesis.** Sub-threshold changes with 2/3 or 3/3 positive folds on E0046 (Haukeli econ + lr 0.05 as in E0060, start storage of all reservoirs E0066) are independent and add up past the noise threshold.

**Change vs parent (E0046).** E0060 (sys_econ_hv, lr 0.05, 900 rounds) + vol_all (15)

**Result.** dev CV 0.98235 (2019 0.98783 / 2020 0.97115 / 2021 0.98806), seed std 0.00006. Gain vs parent +0.00117 (per fold 2019 +0.00082, 2020 +0.00301, 2021 -0.00032); noise threshold 0.00101.
Holdout 2022: 0.98851.
Runtime 19.6 min on IDUN idun-05-35 | 16 cpus | job 25804333; 150 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.950, Haukeli_G1 0.928, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.48531 (folds 2019 0.5608, 2020 0.4449, 2021 0.4502).

**Status.** Passes: +0.0012 vs E0046 (threshold 0.00098; 2019 +0.0008, 2020 +0.0030, 2021 -0.0003), seed std 0.00006; holdout 0.98851 (E0046 0.98797); label shuffle (cell) 0.485. Superseded by E0070.
