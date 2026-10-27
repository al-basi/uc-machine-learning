"""Model fitting helpers. No work at import time."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.data import UNITS, H

NU = len(UNITS)


def case_rows(case_idx):
    """Row indices (case-major, unit, hour) for the given case indices."""
    return (np.asarray(case_idx)[:, None] * (NU * H) + np.arange(NU * H)[None, :]).ravel()


def micro_auc(Y, P):
    """Y, P: arrays with cases on axis 0 (any trailing shape). Same as the Kaggle micro ROC AUC."""
    return float(roc_auc_score(np.asarray(Y).reshape(-1), np.asarray(P).reshape(-1)))


def per_unit_auc(Y, P):
    Y = np.asarray(Y).reshape(len(Y), NU, H)
    P = np.asarray(P).reshape(len(P), NU, H)
    out = {}
    for u, name in enumerate(UNITS):
        y = Y[:, u].ravel()
        out[name] = float(roc_auc_score(y, P[:, u].ravel())) if 0 < y.mean() < 1 else float("nan")
    return out
