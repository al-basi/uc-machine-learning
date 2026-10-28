# E0122 lgbm103_pathsmooth

**Hypothesis.** path_smooth shrinks small leaves toward their parent, a regulariser not tried yet that complements min_data_in_leaf.

**Change vs parent (E0103).** E0103 with path_smooth 0 -> 10

**Result.** dev CV 0.98291 (2019 0.98839 / 2020 0.97160 / 2021 0.98874), seed std 0.00011. Gain vs parent -0.00054 (per fold 2019 -0.00007, 2020 -0.00143, 2021 -0.00012); noise threshold 0.00024.
Runtime 27.5 min on IDUN idun-03-08 | 16 cpus | job 25821087; 177 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.981, Tokke_G1 0.990, Tokke_G2 0.986, Tokke_G3 0.991, Tokke_G4 0.986, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.987, Vinje_G2 0.980, Vinje_G3 0.954, Haukeli_G1 0.924, Songa_G1 0.997, Kjela_G1 0.985, Vesle Kjela_G1 0.990

**Status.** Dropped: -0.0005 vs E0103.
