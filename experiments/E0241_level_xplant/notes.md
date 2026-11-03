# E0241: E0233 + xplant

Verdict: below the limit alone (+0.00010 against 0.0002, holdout -0.00009), used as a member of E0246.

As E0237 for the two-stage model.

Dev 0.99372 vs E0233 0.99363: +0.00010 (+0.00015, +0.00010, +0.00004), below the limit alone. Averaged dev 0.99383. Holdout 0.99300 vs 0.99309.

Weak alone, probably because the two-stage model already sees the predicted level of the other units (not tested). Its value is in the blend, see E0246. Label shuffle within year 0.46677 (0.41711, 0.49394, 0.48927), over all years 0.51776 (0.53289, 0.52349, 0.49690).

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
