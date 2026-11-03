# E0226: plain logit average of E0222 + E0223

Dev 0.99367, holdout 0.99320, public 0.99602. Same recipe as E0221 and E0224 (plain average, no fitted weights). Gains vs E0224: dev
+0.0005, holdout +0.0003, public +0.0004.

The MILP cache takes 2485 s on 40 cores, about 7 h on 4 cores, so the whole notebook should take about 9 h. To verify.

Verified on IDUN (4 cpu, 32 GB, network blocked): 286 min, 15.75 GB, Spearman 0.99939 against the reference, mean absolute difference 0.0030, 0.08 % of the cells differ by more than 0.1. Public of the notebook output 0.99599 (reference 0.99602). The difference comes from the wall clock limit of the MILP (60 s per case), so it depends on the machine. The estimate of 9 h above was too high: 40 parallel solves on one node are slower per core than 4.
