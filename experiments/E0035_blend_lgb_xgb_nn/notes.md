# E0035 blend_lgb_xgb_nn

**Hypothesis.** LightGBM (E0018), XGBoost (E0029) and the sequence NN (E0030) make partly different errors (NN logit correlation with LightGBM 0.93); a logit-space blend with weights fitted on out-of-fold predictions beats the single best model.

**Change vs parent (E0018).** logit blend of E0018 + E0029 + E0030, weights fitted leave-one-fold-out on OOF (final weights on all 3 dev years)

**Result.** dev CV 0.97988 (2019 0.98587 / 2020 0.96907 / 2021 0.98471). Gain vs parent +0.00131 (per fold 2019 +0.00074, 2020 +0.00067, 2021 +0.00251); noise threshold 0.00109.
Holdout 2022: 0.98672.
Runtime 0.0 min on local; ? features; uses_future_volume = false.

Per unit AUC (OOF, seed-averaged): Hogga_G1 0.979, Tokke_G1 0.983, Tokke_G2 0.983, Tokke_G3 0.985, Tokke_G4 0.982, Lio_G1 0.983, Byrte_G1 0.998, Vinje_G1 0.981, Vinje_G2 0.978, Vinje_G3 0.959, Haukeli_G1 0.913, Songa_G1 0.994, Kjela_G1 0.979, Vesle Kjela_G1 0.990

**Status.** dropped: LOFO-weighted blend CV 0.97988 is below the plain logit average of LightGBM + XGBoost (0.98020, computed on the same OOF). The NN hurts 2020 (plain 3-model 0.96507 vs LightGBM 0.97001) while helping 2019/2021. Holdout 0.98672 (E0018 alone 0.98570). Re-blend after fixing the NN on 2020. Note: the first optimiser (Nelder-Mead) did not move from equal weights; replaced by a simplex grid search.
