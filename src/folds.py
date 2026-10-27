"""Purged year folds as index arrays. Same logic as src/split.py, but without loading data at import.

Holdout year 2022 is removed from dev together with the cases that overlap it (7 day purge).
Each dev fold holds out one of VAL_YEARS and purges the training cases within 7 days of it.
"""
import numpy as np
import pandas as pd

TEST_YEARS = [2022]
VAL_YEARS = [2019, 2020, 2021]
GAP_DAYS = 7


def _near(start, years, gap_days):
    gap = pd.Timedelta(days=gap_days)
    out = np.zeros(len(start), dtype=bool)
    for y in years:
        in_y = (start.dt.year == y).to_numpy()
        lo, hi = start[in_y].min() - gap, start[in_y].max() + gap
        out |= ((start > lo) & (start < hi)).to_numpy()
    return out


def make_folds(starts, test_years=TEST_YEARS, val_years=VAL_YEARS, gap_days=GAP_DAYS):
    """starts: Series of case start times (train cases).
    Returns dev_idx, holdout_idx, folds=[(tr_idx, va_idx, year), ...].
    The holdout look trains on dev_idx (dev already excludes cases within gap_days of the holdout)."""
    start = pd.Series(pd.DatetimeIndex(starts)).reset_index(drop=True)
    is_test = start.dt.year.isin(test_years).to_numpy()
    near_test = _near(start, test_years, gap_days)
    dev_mask = ~is_test & ~near_test
    dev_idx = np.flatnonzero(dev_mask)
    holdout_idx = np.flatnonzero(is_test)
    folds = []
    dev_start = start[dev_mask]
    for y in val_years:
        va = dev_mask & (start.dt.year == y).to_numpy()
        near_y = np.zeros(len(start), dtype=bool)
        near_y[dev_idx] = _near(dev_start.reset_index(drop=True), [y], gap_days)
        tr = dev_mask & ~va & ~near_y
        folds.append((np.flatnonzero(tr), np.flatnonzero(va), y))
    return dev_idx, holdout_idx, folds
