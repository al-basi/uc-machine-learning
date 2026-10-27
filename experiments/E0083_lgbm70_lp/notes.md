# E0083 lgbm70_lp

**Hypothesis.** Optimiser imitation (AGENT_GOAL 9.8): a per-case LP of the Totak -> Vinje -> Vinjevatn -> Tokke cascade with Vinjevatn's storage balance gives dispatch that respects the 9.4 Mm3 buffer (Vinje discharges 165 m3/s, Tokke 128). Single-feature AUC equals the mixed threshold, but the storage coupling is information the margins lack.

**Change vs parent (E0070).** add feature group lp (6: LP Tokke / Vinje output, Vinjevatn level, own plant output, weekly means)

**Result.** dev CV 0.98310 (2019 0.98845 / 2020 0.97241 / 2021 0.98844), seed std 0.00018. Gain vs parent +0.00006 (per fold 2019 +0.00008, 2020 +0.00026, 2021 -0.00015); noise threshold 0.00036.
Runtime 27.9 min on IDUN idun-04-03 | 16 cpus | job 25806487; 183 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.928, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.990

**Status.** Dropped: +0.00006, noise. The LP's storage coupling of Vinje and Tokke is already captured by the Totak-Vinjevatn mixed thresholds; optimiser imitation in this simple form adds nothing.
