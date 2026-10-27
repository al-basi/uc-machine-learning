# E0057 lgbm_sys_monotone

**Hypothesis.** SHOP commits a unit when the price beats its threshold; the ON probability should not fall when the price rises relative to the unit's own thresholds. Monotone constraints on these margins regularise the trees and should help most in the unusual price regime of 2020 (and the unseen 2024).

**Change vs parent (E0046).** monotone_increasing on own-threshold margins: price, p_minus_wve, p_div_wve, p_minus_wvs, p_minus_wve_out, in/out/mix60/sys m_z and roll*, mix*_m, sys_tv*/sys_hv50_m (method intermediate)

**Result.** dev CV 0.97993 (2019 0.98634 / 2020 0.96700 / 2021 0.98644), seed std 0.00019. Gain vs parent -0.00124 (per fold 2019 -0.00066, 2020 -0.00113, 2021 -0.00193); noise threshold 0.00101.
Holdout 2022: 0.98786.
Runtime 17.6 min on IDUN idun-03-05 | 16 cpus | job 25803469; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.988, Tokke_G2 0.986, Tokke_G3 0.990, Tokke_G4 0.986, Lio_G1 0.978, Byrte_G1 0.998, Vinje_G1 0.984, Vinje_G2 0.977, Vinje_G3 0.950, Haukeli_G1 0.911, Songa_G1 0.994, Kjela_G1 0.982, Vesle Kjela_G1 0.988

**Status.** Dropped: -0.0012, all folds negative. Monotone constraints on 33 correlated margins restrict the trees too much (the units' true response is not monotone in each margin separately, e.g. start costs and run structure).
