# E0001 LightGBM baseline

**Hypothesis.** A pooled LightGBM on (case, unit, hour) rows with the price, the start and end water value of
the unit's intake reservoir, its start storage and inflow gets well above the single-feature AUCs.

**Change vs parent.** First experiment (no parent). Feature group `base` (18 features): unit_id (categorical),
hour in horizon, UTC hour of day, day of week, day of year, price, intake end/start water value, price minus /
over end water value, price minus start water value, price rank and z-score in the week, weekly price mean and
std, intake start fill fraction, intake inflow (hourly and weekly mean).
Model: LightGBM, lr 0.1, 400 rounds, 127 leaves, min_data_in_leaf 500, feature/bagging fraction 0.8/0.7, L2 1.
These are untuned "sensible defaults" for ~5M rows; tuned later with Optuna.

**Result.** dev CV 0.91588 (2019 0.92874, 2020 0.90929, 2021 0.90962), seed std 0.00075. Holdout 2022 0.93338
(reference look, so later candidates have something to compare to). Runtime 13.4 min local (16 threads).
Per unit (2021 screen): Byrte, Songa, Kjela, Vesle Kjela 0.98-0.999; Vinje 0.71-0.77, Haukeli 0.81, Lio 0.87,
Tokke ~0.90, Hogga 0.93.

**Error analysis.** With the true weekly ON fraction per unit and the model's hour ranking the AUC would be
0.972; with the model's weekly level and perfect timing 0.957. Both the level and the timing need work.

**Status.** kept as reference baseline (parent of the feature experiments). uses_future_volume = false.
Notebook system proven end to end on this experiment (build, verify, one submission).
