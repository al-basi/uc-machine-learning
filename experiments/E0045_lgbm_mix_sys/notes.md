# E0045 lgbm_mix_sys

**Hypothesis.** Tokke follows a mix of the upstream Totak and its intake Vinjevatn water value (single-feature AUC 0.930 vs 0.872 on 2015-2018; Vinjevatn is tiny, so Tokke and Vinje form one system). Adds these system thresholds on top of the intake-outlet mixes of E0042.

**Change vs parent (E0018).** add feature groups mix (4) and sys (4)

**Result.** dev CV 0.98010 (2019 0.98647 / 2020 0.96652 / 2021 0.98731), seed std 0.00049. Gain vs parent +0.00153 (per fold 2019 +0.00134, 2020 -0.00187, 2021 +0.00512); noise threshold 0.00109.
Holdout 2022: 0.98715.
Runtime 14.3 min on IDUN idun-04-03 | 16 cpus | job 25803133; 96 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.987, Tokke_G2 0.985, Tokke_G3 0.988, Tokke_G4 0.984, Lio_G1 0.984, Byrte_G1 0.998, Vinje_G1 0.982, Vinje_G2 0.976, Vinje_G3 0.952, Haukeli_G1 0.916, Songa_G1 0.994, Kjela_G1 0.980, Vesle Kjela_G1 0.990

**Status.** Passes the noise rule (+0.0015), superseded by E0046 (which also adds the econ features over the mixed thresholds). The sys thresholds (Totak-Vinjevatn) carry the gain: compare E0042.
