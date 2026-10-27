# E0036 seqnn_relmargin

**Hypothesis.** The NN fails on 2020 (0.929 vs 0.969 for LightGBM), when prices and water values are near 10 EUR/MWh and all asinh margins look tiny. Scale-free margins (over a case-level price scale, and over the case price std) make the input regime invariant.

**Change vs parent (E0030).** channels_version 1 -> 2 (adds 18 scale-free margin channels)

**Result.** dev CV 0.96533 (2019 0.98042 / 2020 0.94092 / 2021 0.97463), seed std 0.00031. Gain vs parent +0.00567 (per fold 2019 +0.00156, 2020 +0.01167, 2021 +0.00377); noise threshold 0.00077.
Holdout 2022: 0.98198.
Runtime 4.0 min on IDUN idun-06-05 | 8 cpus | job 25802924 | device cuda; 135 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.959, Tokke_G1 0.983, Tokke_G2 0.981, Tokke_G3 0.984, Tokke_G4 0.981, Lio_G1 0.958, Byrte_G1 0.988, Vinje_G1 0.975, Vinje_G2 0.971, Vinje_G3 0.954, Haukeli_G1 0.873, Songa_G1 0.990, Kjela_G1 0.974, Vesle Kjela_G1 0.984

**Status.** kept: +0.0057 over E0030, positive in all folds (2020 +0.0117), above the noise threshold; holdout 0.98198 vs 0.98025. Scale-free margins fix part of the NN's regime problem in 2020.
