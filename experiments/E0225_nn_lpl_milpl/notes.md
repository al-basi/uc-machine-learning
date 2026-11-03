# E0225: unit NN E0204 with lpl and milpl instead of lpm

Three seeds, same settings as E0204. Dev (mean of the seeds) 0.98879 (2019 0.99215, 2020 0.98592, 2021 0.98832), seed std 0.00051, vs E0204 0.98145: +0.0073. The physics features help a neural network at least as much as they helped the trees (E0140 to E0219: +0.0052). Dev of the averaged prediction 0.98986 (0.99283, 0.98704, 0.98971).

Added to E0224 with the fixed weight 0.1 from E0212 (dev, logit average, gain over E0224 per year): +0.00009 / +0.00020 / +0.00025, mean +0.00018. Positive in 3 of 3 years, but below the limit of 0.0002, so not accepted. Other weights were looked at for information only (0.05 +0.00011, 0.15 +0.00020, 0.2 +0.00019) and not used: picking one would tune on dev. No holdout run. The trees and the NN now agree more (logit correlation 0.965), and the blend would need a GPU.
