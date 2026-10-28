# E0127 blend_103_106_124

**Hypothesis.** Adding the per-plant model to E0108 adds within-unit ranking to the level blend.

**Change vs parent (E0108).** plain logit average of E0103 + E0106 + E0124

**Result.** dev CV 0.98391 (2019 0.98857 / 2020 0.97318 / 2021 0.98997). Gain vs parent -0.00020 (per fold 2019 +0.00031, 2020 -0.00141, 2021 +0.00051); noise threshold 0.00020.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.982, Tokke_G1 0.991, Tokke_G2 0.988, Tokke_G3 0.992, Tokke_G4 0.988, Lio_G1 0.985, Byrte_G1 0.998, Vinje_G1 0.986, Vinje_G2 0.977, Vinje_G3 0.949, Haukeli_G1 0.934, Songa_G1 0.997, Kjela_G1 0.986, Vesle Kjela_G1 0.987

**Status.** Borderline, not taken: +0.000238 vs E0108 with a threshold of 0.00024 (2 x the largest member seed std). It gains in 2019 and 2021 but loses 0.001 in 2020, the hardest year, and would add about 60 min to the notebook. Recorded as noise; a candidate to revisit only with more seeds.
