# E0062 lgbm_sys_no1516

**Hypothesis.** 2015-2016 have a different water value regime (e.g. Vatjern far below Vinjevatn, Haukeli ON 80-90 %) and are furthest from the 2023-2024 test years; leaving them out of training may sharpen the model for recent regimes.

**Change vs parent (E0046).** train_exclude_years [2015, 2016] (all fits; validation unchanged)

**Result.** dev CV 0.97846 (2019 0.98685 / 2020 0.96451 / 2021 0.98402), seed std 0.00043. Gain vs parent -0.00272 (per fold 2019 -0.00016, 2020 -0.00363, 2021 -0.00436); noise threshold 0.00101.
Runtime 12.0 min on IDUN 16 cpus job 25803937; ? features; uses_future_volume = false.

**Status.** Dropped (cancelled after dev CV): -0.0027. The oldest years help even though their regime differs; more varied training data beats recency.
