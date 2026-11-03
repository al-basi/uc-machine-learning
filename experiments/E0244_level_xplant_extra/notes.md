# E0244: E0233 + xplant + extra

Verdict: rejected on holdout.

As E0242 for the two-stage model.

Dev 0.99378 vs 0.99363: +0.00016 (+0.00021, +0.00015, +0.00010). Averaged dev 0.99388. Holdout 0.99289, per seed -0.00019 vs E0233.

Fails on the holdout. Suspected but not tested: stage 1 sees the weekly price statistics and is sensitive to the price level of 2022, which was far above the dev years. In the blend with E0242 it gives dev 0.99389 but holdout 0.99315, so E0241 was used instead.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
