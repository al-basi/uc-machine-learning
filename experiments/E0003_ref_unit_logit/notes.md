# E0003 reference: per-unit logistic regression on price vs water value

**Hypothesis.** The economic rule "run when the price exceeds the water value" written as a per-unit
logistic regression (features: price minus / over intake end water value, price minus start water value,
price rank and z-score in the week; standardised on training rows of each fold; 300k rows per unit
sampled per fit; C = 1) gets most of the way. Second predictor type for the report.
**Change.** Reference model (logistic regression instead of GBDT), 5 features.
**Result.** dev CV 0.89779 (2019 0.92042, 2020 0.87759, 2021 0.89535), seed std 0.00001.
Only 0.018 below the 18-feature LightGBM baseline (E0001 0.91588): the simple economic threshold carries most
of the signal of the base features.
**Status.** reference (second predictor type). uses_future_volume = false.
