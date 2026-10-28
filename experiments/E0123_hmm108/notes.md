# E0123 hmm108

**Hypothesis.** Labels are blocky (0.5 to 3.6 switches per unit per week); a two-state HMM (forward-backward) with per-unit switch rates from the training years turns the hourly probabilities into posteriors that respect the blockiness (AGENT_GOAL 9.11).

**Change vs parent (E0108).** post-processing of E0108 OOF: HMM posterior mixed with the raw prediction in logit space, alpha chosen leave-one-year-out (tools: experiments/E0123_hmm108/hmm_eval.py)

**Result.** dev CV 0.98394 (2019 0.98814 / 2020 0.97459 / 2021 0.98910). Gain vs parent -0.00016 (per fold 2019 -0.00013, 2020 -0.00000, 2021 -0.00036); noise threshold 0.00020.
Runtime 3.0 min on local; ? features; uses_future_volume = false.

**Status.** Dropped: -0.00016 (leave-one-year-out alpha). Smoothing helps 2020 and hurts 2019/2021; the GBDT probabilities already carry the block structure through the run/rolling margin features.
