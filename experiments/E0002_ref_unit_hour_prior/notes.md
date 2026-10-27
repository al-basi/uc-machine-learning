# E0002 reference: unit x hour prior

**Hypothesis.** Floor reference: the training-fold mean ON rate per (unit, hour in horizon).
**Change.** Reference model, no inputs except unit and hour. One seed (deterministic).
**Result.** dev CV 0.59270 (2019 0.62169, 2020 0.59782, 2021 0.55858). Unit identity explains little; the
problem is about which weeks and hours a unit runs, not which unit runs more often.
**Status.** reference (not a candidate). uses_future_volume = false.
