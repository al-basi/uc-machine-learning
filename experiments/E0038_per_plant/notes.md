# E0038 per_plant

**Hypothesis.** The pooled model shares trees across units with unit_id as one categorical; Haukeli (unit AUC 0.92) and Vinje_G3 follow unit-specific rules (Haukeli stays off with +8 EUR/MWh margin in 163 weeks). Separate models per plant give each plant its own splits.

**Change vs parent (E0018).** model: one LightGBM per plant (9 models, same params and features)

**Result.** dev CV 0.97640 (2019 0.98380 / 2020 0.96039 / 2021 0.98502), seed std 0.00039. Gain vs parent -0.00217 (per fold 2019 -0.00133, 2020 -0.00800, 2021 +0.00283); noise threshold 0.00109.
Holdout 2022: 0.98353.
Runtime 24.0 min on IDUN idun-05-35 | 16 cpus | job 25802946; 88 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.978, Tokke_G1 0.984, Tokke_G2 0.984, Tokke_G3 0.986, Tokke_G4 0.983, Lio_G1 0.987, Byrte_G1 0.996, Vinje_G1 0.980, Vinje_G2 0.975, Vinje_G3 0.957, Haukeli_G1 0.895, Songa_G1 0.995, Kjela_G1 0.979, Vesle Kjela_G1 0.985

**Status.** Dropped: -0.0022 vs E0018. Per-plant models lose the shared structure across plants, which matters most in the unusual year 2020 (-0.0085); 2021 improves (+0.0024). One joint model with unit_id stays.
