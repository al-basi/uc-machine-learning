# E0245: E0232 + xplant + extra + ucdp + lpsys + hl

Verdict: rejected.

E0242 plus three older groups that were just under the limit when measured on the first LP.

Dev 0.99372 vs E0242 0.99365: +0.00007 (-0.00006, +0.00016, +0.00011). No holdout run.

Below the limit and negative in one year, for 3 more groups.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
