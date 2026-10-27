"""Splits the training cases by year. The settings are in src/config.py.

    from src.split import make_split
    dev_df, test_df, folds = make_split(cfg.df_uc)
    for train_df, val_df in folds:
        ...

Try another split:   cfg.TEST_YEARS = [2021]   then call make_split again.
"""
import pandas as pd

import src.config as cfg


def near(start, years, gap_days):
    """True for cases starting less than gap_days before or after one of `years`.
    A case covers 7 days, so these cases overlap that year and must not be trained on."""
    gap = pd.Timedelta(days=gap_days)
    result = pd.Series(False, index=start.index)
    for y in years:
        in_year = start.dt.year == y
        result |= (start > start[in_year].min() - gap) & (start < start[in_year].max() + gap)
    return result


def make_split(df):
    """Returns dev_df, test_df and folds = [(train_df, val_df), ...], one fold per year in VAL_YEARS."""
    start = df["starttime"]

    # 1. Our own test set. Dev = everything else, minus the cases that overlap the test set
    is_test = start.dt.year.isin(cfg.TEST_YEARS)
    test_df = df[is_test]
    dev_df = df[~is_test & ~near(start, cfg.TEST_YEARS, cfg.GAP_DAYS)]

    # 2. Inside dev: one fold per validation year
    folds = []
    for y in cfg.VAL_YEARS:
        is_val = dev_df["starttime"].dt.year == y
        val_df = dev_df[is_val]
        train_df = dev_df[~is_val & ~near(dev_df["starttime"], [y], cfg.GAP_DAYS)]
        assert len(val_df) > 0, f"no cases left for validation year {y}"
        folds.append((train_df, val_df))

    return dev_df, test_df, folds
