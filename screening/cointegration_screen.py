"""Cointegration screen over every stock pair, corrected for how many pairs are tested.

Each pair gets one ADF test on its log-price spread with the hedge ratio fixed at 1.
Benjamini-Hochberg then controls the share of false discoveries among the pairs kept.
"""
from __future__ import annotations

import numpy as np
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.adfvalues import mackinnonp


def spread_p_values(spreads: np.ndarray) -> np.ndarray:
    """ADF p-value per column (constant, one lag), solved for all columns at once."""
    change = np.diff(spreads, axis=0)
    y, level, lagged = change[1:], spreads[1:-1], change[:-1]
    y, level, lagged = (a - a.mean(axis=0) for a in (y, level, lagged))
    ll, dd, ld = (level**2).sum(0), (lagged**2).sum(0), (level * lagged).sum(0)
    ly, dy = (level * y).sum(0), (lagged * y).sum(0)
    det = ll * dd - ld**2
    b_level = (dd * ly - ld * dy) / det
    b_lagged = (ll * dy - ld * ly) / det
    resid = y - b_level * level - b_lagged * lagged
    std_err = np.sqrt((resid**2).sum(0) / (len(y) - 3) * dd / det)
    return np.array([mackinnonp(t, regression="c", N=1) for t in b_level / std_err])


def passes(p_values: np.ndarray, level: float) -> np.ndarray:
    """Boolean mask of the tests that survive Benjamini-Hochberg at this level."""
    return multipletests(p_values, alpha=level, method="fdr_bh")[0]
