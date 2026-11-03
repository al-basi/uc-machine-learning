# E0237: E0232 + xplant

Verdict: accepted, used through E0242.

xplant: LP and MILP result of every plant on every row (45 features, 5 for each of 9 plants).

Dev 0.99355 vs 0.99331: +0.00023 (+0.00016, +0.00033, +0.00021). Holdout 0.99322 on the averaged prediction, per seed +0.00010.

The largest error is the weekly level per plant, and this gives every unit the same view of the rest of the system.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
