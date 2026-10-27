# E0012 wv_econ

**Hypothesis.** Round 2 of forward selection: econ (run/start-cost economics) was the second best single group (+0.039 over E0001) and should still add on top of wv_all.

**Change vs parent (E0004).** add feature group econ to E0004

**Result.** dev CV 0.97668 (2019 0.98502 / 2020 0.96609 / 2021 0.97892), seed std 0.00029. Gain vs parent +0.00466 (per fold 2019 +0.00081, 2020 +0.01129, 2021 +0.00188); noise threshold 0.00156.
Holdout 2022: 0.98480.
Runtime 8.6 min on IDUN idun-03-07 | 16 cpus | job 25801829; 74 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.975, Tokke_G1 0.980, Tokke_G2 0.980, Tokke_G3 0.982, Tokke_G4 0.979, Lio_G1 0.964, Byrte_G1 0.998, Vinje_G1 0.980, Vinje_G2 0.976, Vinje_G3 0.955, Haukeli_G1 0.914, Songa_G1 0.992, Kjela_G1 0.976, Vesle Kjela_G1 0.990

**Label shuffle test (case).** whole label blocks permuted between cases within each year (unit/hour structure kept; the unit x hour prior E0002 scores 0.593): dev CV 0.64490 (folds 2019 0.6693, 2020 0.6030, 2021 0.6624).

**Label shuffle test (cell).** every label cell permuted within its year: dev CV 0.50789 (folds 2019 0.6137, 2020 0.4837, 2021 0.4263).

**Leakage audit.** (1) New features vs E0004 (group econ): margins of the case-week price over the intake and outlet end water value (d+7) of each unit, run lengths/sums of consecutive hours above or below, rolling and daily margin stats, start-cost scaled run value (p_max and startcost from the topology YAML). Raw columns: price (case hours), water value rows d+7, YAML generator data; all exist for test cases. (2) Label shuffle tests on E0012 (covers wv_all + econ): cell permutation within year 0.50789 (folds 0.614/0.484/0.426, about 0.5 as required); case-block permutation within year 0.64490, above the unit x hour prior (0.593) because the yearly ON rate per unit stays attached to year-level price and water value regimes, which is real signal and not leakage. (3) Gain positive in every dev year (2019 +0.0008, 2020 +0.0113, 2021 +0.0019). (4) uses_future_volume = false.

**Status.** kept (round-2 winner, +0.0047, positive in all folds, above the 0.0016 noise threshold). Holdout 0.98480 (E0004 0.98313): not worse, so the gain is not an overfit. Valid candidate once its notebook passes the reproduction test.
