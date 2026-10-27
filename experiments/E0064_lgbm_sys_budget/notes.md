# E0064 lgbm_sys_budget

**Hypothesis.** The weekly ON level is the main remaining error. For Kjela, Vesle Kjela and Byrte the intake water (start storage above min volume + week inflow) allows fewer than 168 full-discharge hours in 6-16 % of weeks, and Vesle Kjela's level residual correlates 0.22 with this cap. Hours of water budget and its ratio to the profitable hours tell the model when water, not price, limits the week (AGENT_GOAL 9.5/9.8).

**Change vs parent (E0046).** add feature group budget (3: budget_hours, budget_ratio, budget_minus_above); unit q_max from the turbine curves

**Result.** dev CV 0.98109 (2019 0.98675 / 2020 0.96816 / 2021 0.98837), seed std 0.00043. Gain vs parent -0.00008 (per fold 2019 -0.00025, 2020 +0.00002, 2021 -0.00000); noise threshold 0.00101.
Runtime 7.8 min on IDUN idun-05-35 | 16 cpus | job 25804213; 125 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.989, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.982, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.978, Vinje_G3 0.951, Haukeli_G1 0.915, Songa_G1 0.995, Kjela_G1 0.980, Vesle Kjela_G1 0.991

**Status.** Dropped: -0.0001 vs E0046. Vesle Kjela gains (+0.002 OOF AUC) as the residual correlation suggested, Hogga +0.0016, but Haukeli (-0.003), Kjela and Lio lose. Water rarely limits the week; where it does, start fill and weekly inflow already carry it.
