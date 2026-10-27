# E0039 blend_lgb_xgb_nn2

**Hypothesis.** LightGBM (E0018), XGBoost (E0029) and the sequence NN with scale-free margins (E0036) make partly different errors (NN logit correlation with LightGBM 0.93); a logit-space blend with weights fitted on out-of-fold predictions beats the single best model.

**Change vs parent (E0037).** add the NN E0036 as third member to the LightGBM + XGBoost blend E0037 (weights fitted leave-one-fold-out)

**Result.** dev CV 0.98023 (2019 0.98620 / 2020 0.96951 / 2021 0.98500). Gain vs parent +0.00008 (per fold 2019 +0.00072, 2020 -0.00190, 2021 +0.00141); noise threshold 0.00020.
Holdout 2022: 0.98719.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.979, Tokke_G1 0.984, Tokke_G2 0.983, Tokke_G3 0.986, Tokke_G4 0.983, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.982, Vinje_G2 0.978, Vinje_G3 0.959, Haukeli_G1 0.914, Songa_G1 0.994, Kjela_G1 0.979, Vesle Kjela_G1 0.989

**Status.** dropped: LOFO-weighted CV 0.98023 vs E0037 0.98020 (+0.00003, below noise; 2019 +0.0007, 2020 -0.0019, 2021 +0.0014). Holdout improves (0.98719 vs 0.98575) but the protocol requires a dev CV gain. The NN still hurts 2020.
