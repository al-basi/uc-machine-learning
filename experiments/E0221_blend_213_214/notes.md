# E0221: plain logit average of E0213 + E0214

Dev 0.99163 (2019 0.99350, 2020 0.98736, 2021 0.99403) vs E0147 0.98843, holdout 0.99192 vs 0.98979, public 0.99530 vs 0.99278.
The gains on dev (+0.0032), holdout (+0.0021) and public (+0.0025) agree. The blend was fixed before any of the three scores
were seen: same recipe as E0147, plain average with no fitted weights.

Open: shuffle audit, notebook verified on 4 cpu / 32 GB.
