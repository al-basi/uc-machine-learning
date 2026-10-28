# E0099 lgbm87_spill

**Hypothesis.** As E0098, for the two-stage level model, whose stage 1 predicts the weekly ON level that spill pressure drives.

**Change vs parent (E0087).** E0087 + spill

**Result.** dev CV 0.98312 (2019 0.98710 / 2020 0.97408 / 2021 0.98819), seed std 0.00020. Gain vs parent -0.00021 (per fold 2019 -0.00022, 2020 -0.00060, 2021 +0.00018); noise threshold 0.00041.
Runtime 28.2 min on IDUN idun-04-02 | 16 cpus | job 25812490; 195 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.991, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.987, Lio_G1 0.979, Byrte_G1 0.998, Vinje_G1 0.985, Vinje_G2 0.979, Vinje_G3 0.954, Haukeli_G1 0.937, Songa_G1 0.997, Kjela_G1 0.978, Vesle Kjela_G1 0.989

**Status.** Dropped: 0.98312 vs E0087 0.98334. Spill pressure does not help the two-stage model (its stage 1 already sees start storage and inflow means).
