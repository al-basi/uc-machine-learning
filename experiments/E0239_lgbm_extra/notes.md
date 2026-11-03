# E0239: E0232 + extra

Verdict: below the limit alone, used through E0242.

extra: weekly price statistics, price before the case, head and run-of-river share (17).

Dev 0.99340 vs 0.99331: +0.00009 (+0.00015, +0.00006, +0.00006). No holdout run.

Small on its own, positive in 3 of 3 years, so it was kept for the combination test.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
