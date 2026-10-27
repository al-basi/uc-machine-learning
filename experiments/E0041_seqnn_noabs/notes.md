# E0041 seqnn_noabs

**Hypothesis.** The NN still loses most in 2020, the low-price year. Without absolute price-level channels (raw price, water value levels, asinh margins) it cannot key on the year's price regime and must use the scale-free margins.

**Change vs parent (E0036).** drop channels with prefixes p_ash, wve_, m_ (36 channels); keep scale-free margins, ranks, flags

**Result.** dev CV 0.96853 (2019 0.97861 / 2020 0.95803 / 2021 0.96895), seed std 0.00030. Gain vs parent +0.00320 (per fold 2019 -0.00181, 2020 +0.01711, 2021 -0.00569); noise threshold 0.00062.
Holdout 2022: 0.97597.
Runtime 4.0 min on IDUN idun-06-05 | 8 cpus | job 25802980 | device cuda; 116 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.965, Tokke_G1 0.977, Tokke_G2 0.979, Tokke_G3 0.980, Tokke_G4 0.979, Lio_G1 0.948, Byrte_G1 0.985, Vinje_G1 0.972, Vinje_G2 0.966, Vinje_G3 0.953, Haukeli_G1 0.901, Songa_G1 0.987, Kjela_G1 0.976, Vesle Kjela_G1 0.987

**Status.** Dropped. Mean dev gain +0.0032 comes from 2020 alone (+0.017); 2019 (-0.0018) and 2021 (-0.0057) get worse and the 2022 holdout drops 0.0060. Absolute price channels carry real information outside the low-price year; the 2020 weakness must be fixed another way (extra normalised channels, not replacing the absolute ones).
