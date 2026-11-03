# E0219: E0213 with lpl and milpl

Tunnel and penstock head losses (`loss=True` in `src/shop_milp.py`): units start in a fixed order and each gets the power it
adds to the plant, so a later unit needs a higher price. Measured before the change: Tokke G1 0.84, G3 0.91, G4 0.97, G2 1.06 of
the water value; the physics gives 1.00, 1.01, 1.04, 1.08, same order but a smaller spread. Plus the schedule of the MILP with
the same objective as features (it has the start costs the LP lacks). MILP + LP alone on 128 sampled cases: 0.9795 / 0.9828,
was 0.9712 / 0.9760.

Dev 0.99265 (2019 0.99404, 2020 0.98941, 2021 0.99449) vs E0213 0.99064: +0.0020, positive in 3 of 3 years, seed std 0.00009.
Holdout 2022 0.99295 vs 0.99197.
