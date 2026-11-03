# E0242: E0232 + xplant + extra

Verdict: accepted, member of E0246.

The two groups from E0237 and E0239 together.

Dev 0.99365 vs 0.99331: +0.00034 (+0.00032, +0.00044, +0.00026), seed std 0.00003. Averaged dev 0.99376. Holdout 0.99329, per seed 0.99320 vs 0.99302 (+0.00018).

Small gains that add up: 0.00023 + 0.00009 gave 0.00034. Label shuffle within year 0.56272 (0.58556, 0.54236, 0.56022), which is above 0.5. Over all years 0.51041 (0.50650, 0.55073, 0.47401). The within-year shuffle keeps the ON rate of each year, and the price statistics can recognise the year, so a score above 0.5 against the true labels does not by itself mean leakage. The over-all-years result supports this, but it is one permutation and single years spread about 0.05.

Compared with the parent on the mean of the per-seed scores. Acceptance: dev gain at least max(0.0002, 2 x seed std), positive in at least 2 of 3 years, holdout does not drop.

Source of the idea: tips from another team's write-up, and combining small positive groups. Hardware: IDUN, 28 CPUs per fold job. Parent members solve the MILP without a time limit (milpqn).
