# E0052 lgbm_linthr

**Hypothesis.** The hand-made mixed thresholds gave +0.0026; a per-unit linear threshold over price and all 9 end water values, fitted by logistic regression on the training rows of each fit only, generalises them to every unit (Hogga, Haukeli, Lio).

**Change vs parent (E0046).** model.type lgbm -> lgbm_linthr (adds fold-fitted features linthr_m, linthr_z)

**Result.** dev CV 0.97264 (2019 0.98641 / 2020 0.95225 / 2021 0.97925), seed std 0.00077. Gain vs parent -0.00854 (per fold 2019 -0.00059, 2020 -0.01589, 2021 -0.00913); noise threshold 0.00153.
Runtime 10.5 min on IDUN idun-03-06 | 16 cpus | job 25803292; ? features; uses_future_volume = false.

**Status.** Dropped (cancelled after dev CV): 0.97264, -0.0085 vs E0046, 2020 -0.016. A per-unit logistic threshold fitted on the training years becomes the dominant split and does not transfer to a year with a different price regime; fixed physical mixes do. Lesson: no fold-fitted linear thresholds.
