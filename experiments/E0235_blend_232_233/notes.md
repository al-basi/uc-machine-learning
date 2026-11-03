# E0235: E0226 with the MILP solved without a time limit

Plain logit average of E0232 + E0233. Dev 0.99367 (0.99429, 0.99127, 0.99546), E0226 0.99367. Holdout 0.99315, E0226 0.99320. No gain was expected: the point is that the notebook repeats its own output.

## What makes a run repeat

- MILP: 3440 of 3440 cases that finished within 60 s gave the identical schedule again without the limit, on other nodes, so HiGHS repeats itself as long as the clock does not stop it (same for milpl: 3600 of 3600). The limit was the only source of variation we found there.
- Time without the limit, measured with 32 processes on one node: milpq 28.9 CPU hours, of which 14.7 in the 207 cases that hit the limit (median 136 s, longest 2900 s); milpl 12.0 CPU hours (47 cases, 3.0 hours, longest 1422 s).
- Quality: the MILP alone does not get closer to SHOP. Level MAE on dev for milpl 0.0546 with and without the limit. On random dev cases a tighter gap does not help either: 0.0399 (gap 0.1 %) vs 0.0403 (0.01 %) on 197 cases, 0.0392 vs 0.0395 (0.001 %) on 192 cases.
- Trees: LightGBM and XGBoost on 4 threads, 40 rounds on all training cases: same prediction hash twice and on two node types (tools/analysis/tree_determinism.py). The LightGBM modes auto, col-wise and row-wise gave the same hash; auto picked row-wise, which is also the fastest, so the notebook fixes `deterministic` and `force_row_wise`.
