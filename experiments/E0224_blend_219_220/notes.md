# E0224: plain logit average of E0219 + E0220

Dev 0.99316 (2019 0.99426, 2020 0.99048, 2021 0.99472), holdout 0.99293, public 0.99565. Same recipe as E0221 (plain average, no
fitted weights). Gains vs E0221: dev +0.0015, holdout +0.0010, public +0.0004.

The MILP cache takes 1437 s on 40 cores, about 4 h on 4 cores, so the notebook should stay inside 12 h. To verify.
