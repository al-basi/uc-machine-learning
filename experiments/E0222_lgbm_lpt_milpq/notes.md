# E0222: E0219 with lpt and milpq

The MILP gets convex PQ curves (water at the minimum load, then two slopes to the best point and to full load) and the tunnel into
Vaamarvatn counts as head loss of Vinje; the LP gets the tunnel loss only. MILP alone on 64 sampled cases: weekly level error 0.124
to 0.102 (2015-2018) and 0.139 to 0.116 (2019-2021).

Dev 0.99332 (2019 0.99410, 2020 0.99063, 2021 0.99521) vs E0219 0.99265: +0.0007, positive in 3 of 3 years, seed std 0.00005.
Holdout 2022 0.99321 vs 0.99295.
