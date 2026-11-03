# E0240: E0232 + volume_future + rel_wk

Verdict: rejected.

Net release over the week per reservoir (15), from real measurements. uses_future_volume: true.

Dev 0.99321 vs 0.99331: -0.00011 (-0.00006, -0.00037, +0.00011). No holdout run.

Even with the real weekly release the model does not gain. The group uses future volumes (uses_future_volume: true).

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
