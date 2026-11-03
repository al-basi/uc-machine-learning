# E0246: plain logit average of E0242 + E0241

Dev 0.99389 on the plain average (0.99453, 0.99151, 0.99562), E0235 0.99367: +0.00021 (+0.00024, +0.00024, +0.00016). Holdout 0.99320, E0235 0.99315 (+0.00005), E0226 0.99320. Public 0.99610, E0226 0.99602, E0235 0.99599.

Chosen on dev and holdout before the public score was read. The fitted weights end at E0242 0.35 / E0241 0.65 and give dev 0.99388, so the plain average is used.

## Blends compared on the fold predictions

| blend | dev | gain vs E0235 | holdout | gain |
|---|---|---|---|---|
| E0232 + E0233 (E0235) | 0.99367 | | 0.99315 | |
| E0242 + E0233 | 0.99384 | +0.00017 | 0.99325 | +0.00010 |
| E0242 + E0241 (this one) | 0.99389 | +0.00021 | 0.99320 | +0.00005 |
| E0242 + E0244 | 0.99389 | +0.00022 | 0.99315 | -0.00000 |

## Label shuffle

Training labels permuted, scored against the true labels.

| | within year | over all years |
|---|---|---|
| E0242 | 0.56272 (0.58556, 0.54236, 0.56022) | 0.51041 (0.50650, 0.55073, 0.47401) |
| E0241 | 0.46677 (0.41711, 0.49394, 0.48927) | 0.51776 (0.53289, 0.52349, 0.49690) |

E0242 is above 0.5 in the within-year shuffle. That shuffle keeps the ON rate of each year, and the price statistics in `extra` can recognise the year, so this does not by itself mean leakage. Over all years both are close to 0.5 on average, which supports the explanation. It is one permutation with one seed, and single years still spread about 0.05, so this is support and not proof. The test does not cover future information as such: `xplant` and `extra` only use the same inputs as the other LP, MILP and price features, and neither uses future volumes.

## State

The submission is a full fit on 28 CPUs from the pipeline (full fits 11.8 and 11.7 min), not notebook output. No notebook yet: it needs the `xplant` and `extra` code, and a verified run on 4 CPUs and 32 GB. Until then E0226 and E0235 are the ones with a notebook.
