"""Checks for the false-discovery post-mortem strategy, random_strat1_pairs.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import random_strat1_pairs as strat


@pytest.fixture(scope="module")
def prices():
    return pd.read_csv(ROOT / "prices.txt", sep=r"\s+").to_numpy().T


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_p_values_match_statsmodels(prices):
    """The all-pairs shortcut must agree with statsmodels, pair by pair."""
    log_p = np.log(prices[:, :1000])
    spreads = (log_p[21:41] - log_p[1:21]).T
    expected = [adfuller(s, maxlag=1, autolag=None, regression="c")[1] for s in spreads.T]
    np.testing.assert_allclose(strat.spread_p_values(spreads), expected, rtol=1e-6)


def test_forecast_pulls_a_stretched_pair_together():
    """Two instruments share a random walk, so the rich one should be forecast down."""
    rng = np.random.default_rng(0)
    walks = np.cumsum(rng.normal(0, 0.01, (4, 800)), axis=1)
    gap = np.zeros(800)
    for t in range(1, 800):
        gap[t] = 0.8 * gap[t - 1] + rng.normal(0, 0.005)
    gap[-1] = 0.05
    log_p = np.vstack([walks[0], walks[1], walks[1] + gap, walks[2], walks[3]])
    forecast = strat.pair_forecast(np.exp(log_p))
    assert forecast[2] < 0 < forecast[1]
    assert forecast[0] == 0     # ALGO is never paired
