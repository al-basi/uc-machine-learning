# E0238: E0232 + lpt4

Verdict: rejected.

lpt4: the LP with tunnel loss and start and stop costs at 4x (cache built in 99 s, all 3647 cases solved).

Dev 0.99326 vs 0.99331: -0.00005 (+0.00002, -0.00025, +0.00008). No holdout run.

The 4x LP runs in blocks and has other shadow prices, as the tips file says, but it gave no gain as an addition to our 1x LP and the MILP. It was added to the existing features, not used in place of them, so this does not test the form used in the tips file.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
