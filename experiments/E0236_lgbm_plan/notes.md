# E0236: E0232 + plan

Verdict: rejected.

plan: distance to the nearest switch, run length and starts of the LP and MILP plans, plus plant level plan features (9).

Dev 0.99333 vs E0232 0.99331: +0.00001 (+0.00004, -0.00001, +0.00001). Below the limit, no holdout run.

The timing in the plans adds nothing here, probably because the margin runs already give it (not tested). It was top ranked in the tips file on a model built on LP plans; our model already has the margin features.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
