# E0044 seqnn_mix

**Hypothesis.** Vinje and Haukeli follow thresholds between the intake and outlet end water value (single-feature AUC 0.963 for Vinje at 0.4 wv_in + 0.6 wv_out). Giving the NN these per-plant mixed margins directly should help its weakest units.

**Change vs parent (E0036).** channels_version 2 -> 3 (adds 32 per-plant mixed-threshold margin channels)

**Result.** dev CV 0.96788 (2019 0.97985 / 2020 0.94793 / 2021 0.97587), seed std 0.00170. Gain vs parent +0.00256 (per fold 2019 -0.00058, 2020 +0.00701, 2021 +0.00124); noise threshold 0.00341.
Holdout 2022: 0.98307.
Runtime 4.1 min on IDUN idun-06-05 | 8 cpus | job 25803109 | device cuda; 167 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.965, Tokke_G1 0.984, Tokke_G2 0.984, Tokke_G3 0.986, Tokke_G4 0.984, Lio_G1 0.958, Byrte_G1 0.986, Vinje_G1 0.978, Vinje_G2 0.971, Vinje_G3 0.956, Haukeli_G1 0.886, Songa_G1 0.991, Kjela_G1 0.974, Vesle Kjela_G1 0.982

**Status.** Not significant: +0.0026 vs E0036 with seed std 0.0017 (threshold 0.0034). Kept as the NN line's reference only because it is not worse on any fold by more than noise; LightGBM remains the main model.
