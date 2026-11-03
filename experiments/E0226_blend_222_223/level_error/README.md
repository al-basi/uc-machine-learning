# The weekly level error of E0226

Dev OOF of E0222 + E0223, scripts in tools/analysis/level_*.py. With the true weekly ON share of each (case, unit) the AUC would be 0.99846 instead of 0.99367. That is a bound, not a target: it needs each unit's exact number of hours for the week.

**Not a slow regime.** Oracle by resolution (AUC, mean of the dev years): per unit and year 0.99416, quarter 0.99460, month 0.99510, ISO week 0.99633; per case and all units together 0.99546, per case and plant 0.99780, per case and unit 0.99846. Autocorrelation of the error is 0.12-0.60 at lag 1 and at most 0.20 at lags of 7 cases and more.

**Not noise the model cannot follow.** On the 144 hours two neighbouring cases share, the true share moves 0.119 on average, the model 0.113 and the MILP 0.115. Model move and true move correlate 0.88 (mean over units), and the model's error on those hours is 0.038. The true level of the neighbouring cases is a poor guess (AUC 0.943, MAE 0.121), and averaging the model's own level over neighbouring cases makes it worse (AUC 0.982). This does not say how much of the rest is noise in the SHOP runs.

**Mostly near the threshold in the low price years.** Share of the level error in the (case, unit) rows with at least 15 % of the hours within 2 EUR/MWh of a zero LP margin: 2019 88 %, 2020 96 %, 2021 53 %, 2022 7 %. Those rows have MAE 0.075 against 0.011 for the rest (dev). There the model's threshold is off by a median of 0.14-0.85 EUR/MWh per unit, about 1-4.5 % of the water value. The model's own uncertainty, mean p(1-p), has rank correlation 0.94 with its absolute error.

**The test years are different.** Share of (case, unit) rows near the threshold: 2019 36 %, 2020 64 %, 2021 20 %, 2022 3 %, 2023 11 %, 2024 18 %. So the near-threshold error should weigh less on the test set than on dev, which would fit a public score above the dev score (not tested directly). 2021 is the dev year closest to the test years in this respect.

**In 2022 the error is elsewhere.** Rows far from the threshold have MAE 0.029 there against 0.006 in 2019-2020, and only 40 % of them are all on or all off, against 82-92 %. The largest unit errors are Lio 0.066, Hogga 0.051, Haukeli 0.048. The holdout model has never seen prices at that level, so part of this can be extrapolation.

**No sign of hidden outages.** Runs of at least 3 neighbouring cases where a unit stands still all week while model and MILP expect it to run: 3 in 1455 cases. 75 % of the error is in weeks where the unit runs part of the time.

**Plant before unit.** Most of the gain sits in the plant's total: per case and plant 0.99780 of the 0.99846. Largest gain from one unit alone: Haukeli 0.0011, Vinje G3 0.0006. Errors of Tokke and Vinje units correlate up to 0.58.

**Tried against it, no gain.** Tighter MILP gap (E0235 notes). LightGBM and XGBoost and their blends stop at about 0.9937-0.9938 and CatBoost lower, so the limit looks like the features rather than the model. For Tokke G2-G4 the threshold follows price and water value (rank correlation 0.44-0.70), but the model's remaining gap does not (-0.19 to 0.00), so the trees have already taken this up.
