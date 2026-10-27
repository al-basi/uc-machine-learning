# E0059 lgbm_sys_wkdist

**Hypothesis.** Weekly ON level is now the main error (oracle 0.9936 with the true weekly count). The weekly distribution of the margin over the unit's thresholds (price duration curve relative to the threshold) tells how many hours are worth running; the model so far only sees the fraction above and daily means.

**Change vs parent (E0046).** add feature group wkdist (20: margin quantiles 10-90 % over the week for in/out/mix60/sys thresholds)

**Result.** dev CV 0.98114 (2019 0.98691 / 2020 0.96862 / 2021 0.98790), seed std 0.00021. Gain vs parent -0.00003 (per fold 2019 -0.00010, 2020 +0.00048, 2021 -0.00048); noise threshold 0.00101.
Holdout 2022: 0.98794.
Runtime 19.1 min on IDUN idun-03-11 | 16 cpus | job 25803490; 142 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.988, Tokke_G2 0.985, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.949, Haukeli_G1 0.924, Songa_G1 0.995, Kjela_G1 0.981, Vesle Kjela_G1 0.989

**Status.** Dropped: -0.00003, noise. The weekly margin distribution adds nothing beyond frac_above_wk and the daily/rolling margins; the weekly-level error is not a missing summary of the price-threshold curve.
