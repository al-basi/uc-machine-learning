# E0138 lgbm103_milp

**Hypothesis.** A full-system unit commitment MILP per case (production cost = intake water value, start costs, p_min, reservoir network with Vinjevatn coupling, min flow and volume) imitates SHOP jointly across units; its schedule adds what the per-row features cannot see.

**Change vs parent (E0103).** E0103 + milp (5 features from the MILP schedule)

**Result.** dev CV 0.98608 (2019 0.98887 / 2020 0.98074 / 2021 0.98863), seed std 0.00007. Gain vs parent +0.00263 (per fold 2019 +0.00041, 2020 +0.00770, 2021 -0.00023); noise threshold 0.00024.
Runtime 28.7 min on IDUN idun-04-02 | 16 cpus | job 25823911; 182 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.990, Tokke_G2 0.988, Tokke_G3 0.991, Tokke_G4 0.988, Lio_G1 0.986, Byrte_G1 0.999, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.955, Haukeli_G1 0.945, Songa_G1 0.997, Kjela_G1 0.987, Vesle Kjela_G1 0.990

**Status.** Full-system MILP schedule features: +0.0026 over E0103, mostly 2020 (+0.0077), the regime year the per-row features handle worst.
