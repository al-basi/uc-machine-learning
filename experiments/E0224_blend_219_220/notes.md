# E0224: plain logit average of E0219 + E0220

Dev 0.99316 (2019 0.99426, 2020 0.99048, 2021 0.99472), holdout 0.99293, public 0.99565. Same recipe as E0221 (plain average, no
fitted weights). Gains vs E0221: dev +0.0015, holdout +0.0010, public +0.0004.

The MILP cache takes 1437 s on 40 cores, about 4 h on 4 cores, so the notebook should stay inside 12 h. To verify.

Shuffle audit (cell, one seed): E0219 0.512 (2019 0.571, 2020 0.448, 2021 0.516), E0220 0.483 (0.410, 0.490, 0.547). E0213 0.522,
E0214 0.482. No sign of leakage: the LP and MILP see only the inputs of the case.

Verified on IDUN (4 cpu, 32 GB, network blocked): 196 min, 15.75 GB, Spearman 0.99947 against the reference, mean absolute difference 0.0032, 0.1 % of the cells differ by more than 0.1. Public of the notebook output 0.99563 (reference 0.99565). The difference comes from the wall clock limit of the MILP (60 s per case), so it depends on the machine.
