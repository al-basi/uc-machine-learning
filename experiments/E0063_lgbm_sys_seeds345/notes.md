# E0063 lgbm_sys_seeds345

**Hypothesis.** Seed variance measurement (AGENT_GOAL section 5: measure seed variance of the current best). E0046's seed std 0.00051 from 3 seeds is a rough estimate that sets the noise threshold; 3 more seeds give a 6-seed estimate.

**Change vs parent (E0046).** identical to E0046, seeds [3, 4, 5]; no holdout, no full fit

**Result.** dev CV 0.98163 (2019 0.98656 / 2020 0.97037 / 2021 0.98796), seed std 0.00042. Gain vs parent +0.00045 (per fold 2019 -0.00045, 2020 +0.00223, 2021 -0.00042); noise threshold 0.00101.
Runtime 8.5 min on IDUN idun-03-03 | 16 cpus | job 25804027; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.989, Tokke_G2 0.987, Tokke_G3 0.990, Tokke_G4 0.987, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.951, Haukeli_G1 0.921, Songa_G1 0.994, Kjela_G1 0.981, Vesle Kjela_G1 0.988

**Status.** Measurement only. E0046 with seeds 3, 4, 5 gives 0.98163 (seeds 0-2: 0.98117). Six seeds: mean 0.98140, seed std 0.00049, so the noise threshold for children of E0046 stays 0.0010. Fold seed std: 2019 0.00028, 2020 0.0016, 2021 0.00036: 2020 dominates the noise.
