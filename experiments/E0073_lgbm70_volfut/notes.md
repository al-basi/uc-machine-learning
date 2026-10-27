# E0073 lgbm70_volfut

**Hypothesis.** Greedy round 6 on E0070: within-week storage (flagged uses_future_volume).

**Change vs parent (E0070).** add feature group volume_future (8, uses_future_volume=true)

**Result.** dev CV 0.98301 (2019 0.98849 / 2020 0.97201 / 2021 0.98852), seed std 0.00028. Gain vs parent -0.00003 (per fold 2019 +0.00012, 2020 -0.00015, 2021 -0.00007); noise threshold 0.00057.
Runtime 25.0 min on IDUN idun-05-35 | 16 cpus | job 25805708; 185 features; uses_future_volume = true.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.953, Haukeli_G1 0.927, Songa_G1 0.996, Kjela_G1 0.984, Vesle Kjela_G1 0.990

**Status.** Dropped: -0.00003 vs E0070. uses_future_volume = true. Ablation for the report: on the final feature set the within-week storage adds nothing.
