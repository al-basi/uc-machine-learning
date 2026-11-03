# E0228: two-stage XGBoost on lpt and milpq

E0150 with lpt and milpq, on 4 CPUs and 32 GB. Dev of the averaged prediction 0.99371 (0.99432, 0.99135, 0.99546), per seed 0.99358, seed std 0.00005. Holdout 2022 0.99286 (per seed 0.99237, 0.99281, 0.99298). About 11 minutes per seed. E0226 has dev 0.99367 and holdout 0.99320, so one XGBoost model reaches the dev score of the LightGBM blend and is weaker on 2022.

Blends on dev (equal weights in logit space, gain over E0226): E0223 + E0228 +0.00012 (holdout 0.99304); E0222 + E0223 + E0227 + E0228 +0.00004; these four + E0229 0.00000. All below the limit of 0.0002, none accepted. Logit correlation between the five models 0.983 to 0.997.
