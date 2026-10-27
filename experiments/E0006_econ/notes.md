# E0006 econ

**Hypothesis.** SHOP starts a unit when the margin over the water value covers start/stop costs over a run. Run length, run margin sum, rolling and daily margins against the intake and outlet end water value describe this.

**Change vs parent (E0001).** add feature group econ (29 features)

**Result.** dev CV 0.95496 (2019 0.96589 / 2020 0.94320 / 2021 0.95580), seed std 0.00161. Gain vs parent +0.03908 (per fold 2019 +0.03714, 2020 +0.03391, 2021 +0.04618); noise threshold 0.00323.
Runtime 6.7 min on IDUN idun-03-07 | 16 cpus | job 25801811; 47 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.938, Tokke_G1 0.948, Tokke_G2 0.923, Tokke_G3 0.937, Tokke_G4 0.920, Lio_G1 0.949, Byrte_G1 0.998, Vinje_G1 0.974, Vinje_G2 0.972, Vinje_G3 0.952, Haukeli_G1 0.826, Songa_G1 0.989, Kjela_G1 0.968, Vesle Kjela_G1 0.991

**Status.** dropped as a single change (round 1 of forward selection, parent E0001). Real gain, second best group; re-tested on top of E0004 in E0012.
