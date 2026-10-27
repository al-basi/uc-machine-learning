# E0071 catboost_sys

**Hypothesis.** A third tree family with a different tree structure (CatBoost symmetric trees, ordered boosting) on the E0046 features makes errors less correlated with LightGBM than XGBoost does, which helps a blend (AGENT_GOAL 9.9).

**Change vs parent (E0046).** model CatBoost (600 rounds, lr 0.12, depth 8, l2 3, border_count 254, GPU) instead of LightGBM

**Result.** dev CV 0.97759 (2019 0.98482 / 2020 0.96531 / 2021 0.98263), seed std 0.00038. Gain vs parent -0.00359 (per fold 2019 -0.00219, 2020 -0.00282, 2021 -0.00575); noise threshold 0.00101.
Runtime 4.5 min on IDUN idun-07-06 | 8 cpus | job 25805327; 122 features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.980, Tokke_G1 0.986, Tokke_G2 0.984, Tokke_G3 0.988, Tokke_G4 0.983, Lio_G1 0.970, Byrte_G1 0.996, Vinje_G1 0.979, Vinje_G2 0.974, Vinje_G3 0.951, Haukeli_G1 0.907, Songa_G1 0.992, Kjela_G1 0.979, Vesle Kjela_G1 0.987

**Status.** Weaker alone (-0.0036 vs E0046), but the least correlated tree model so far (OOF logit correlation 0.971 with LightGBM, XGBoost 0.988): kept as a blend member. Trained on an A100 (task_type GPU); a notebook would need the CPU path, which is slow (hours per fit).
