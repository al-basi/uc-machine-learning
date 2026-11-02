# E0213: E0140 with lpm replaced by lpv

The old LP let a plant run and pass its water around the plant below at bypass cost 10, because stored water had no
value of its own. So Vinje and Tokke were decoupled and the shadow values of the network said little.

`dump="value"` in `src/shop_milp.py` charges every river leaving a reservoir the water value it skips, from
`System.water_potential`. No fitted parameter. The standalone LP margin went from 0.900 to 0.958 on 2015-2018 (512 sampled
cases, 2022 kept out).

Dev 0.99064 (2019 0.99316, 2020 0.98499, 2021 0.99375) vs E0140 0.98741: +0.0032, positive in 3 of 3 years, seed std 0.00009.
Holdout 2022 0.99197 vs 0.98961. E0215 (keeping lpm next to lpv) adds nothing, so lpm is replaced.
