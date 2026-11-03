# E0226: plain logit average of E0222 + E0223

Dev 0.99367, holdout 0.99320, public 0.99602. Same recipe as E0221 and E0224 (plain average, no fitted weights). Gains vs E0224: dev
+0.0005, holdout +0.0003, public +0.0004.

The MILP cache takes 2485 s on 40 cores, about 7 h on 4 cores, so the whole notebook should take about 9 h. To verify.

Shuffle audit (cell, one seed, the same permutation for all): E0222 0.521 (2019 0.581, 2020 0.496, 2021 0.487), E0223 0.476 (0.459,
0.452, 0.516). The means are near 0.5. The 2019 fold of the plain model stays at 0.57-0.58 across E0213, E0219 and E0222 with this
one permutation; other permutations were not run for the trees.
