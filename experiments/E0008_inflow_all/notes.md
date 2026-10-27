# E0008 inflow_all

**Hypothesis.** Weekly inflow of every reservoir and the river shows how much water must pass through the cascade this week.

**Change vs parent (E0001).** add feature group inflow_all (18 features)

**Result.** dev CV 0.91827 (2019 0.93195 / 2020 0.90969 / 2021 0.91317), seed std 0.00234. Gain vs parent +0.00239 (per fold 2019 +0.00321, 2020 +0.00040, 2021 +0.00355); noise threshold 0.00469.
Runtime 5.8 min on IDUN idun-03-16 | 16 cpus | job 25801813; 36 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.938, Tokke_G1 0.942, Tokke_G2 0.909, Tokke_G3 0.927, Tokke_G4 0.903, Lio_G1 0.946, Byrte_G1 0.995, Vinje_G1 0.718, Vinje_G2 0.719, Vinje_G3 0.742, Haukeli_G1 0.734, Songa_G1 0.987, Kjela_G1 0.971, Vesle Kjela_G1 0.992

**Status.** dropped: gain +0.0024 is below the noise threshold (2 x seed std = 0.0047). Re-tested on top of E0004 in E0017.
