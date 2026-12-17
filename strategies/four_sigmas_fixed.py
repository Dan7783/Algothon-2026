"""The main book with its mistakes fixed: which pairs it trades, and how it combines signals.

four_sigmas trades 88 pairs, and lets pair votes and the ridge sleeve outvote each other.
This version keeps its two ideas and changes how they are used:

1. Pairs are re-screened every day on past prices, and only those that pass
   Benjamini-Hochberg at 1% across all 1,225 stock pairs are used.
2. Each pair and the ridge lead-lag model forecast tomorrow's return, and the forecasts
   are added instead of voting.
3. The total becomes one portfolio direction through a covariance matrix, traded at the
   full limit in every instrument, ALGO included.

The four settings below were chosen on days 501-1000 from 64 combinations, by
experiments/_select_fixed_book.py. Written after the competition as a post-mortem. See
docs/05-validation-and-overfitting/false-discovery-postmortem.md.

    python eval.py --module four_sigmas_fixed --start 1001 --end 1500

FIXED_BOOK_PAIRS in the environment can be "corrected" (default), "uncorrected" (every
pair with p < 0.05) or "none".
"""
from __future__ import annotations

import os
from typing import NamedTuple

import numpy as np
from sklearn.covariance import ledoit_wolf

from cointegration_screen import passes, spread_p_values

PAIRS = os.environ.get("FIXED_BOOK_PAIRS", "corrected")
FDR_LEVEL = 0.01
MIN_HISTORY = 252
LIMITS = np.array([100_000.0] + [10_000.0] * 50)    # ALGO, then the stocks


class Settings(NamedTuple):
    penalty: float = 0.3        # ridge penalty on the lead-lag matrix
    rank: int = 5               # lead-lag patterns kept (0 keeps all)
    shrinkage: float = 1.0      # extra weight on the diagonal of the covariance
    trade_algo: bool = True


def pair_forecast(log_prices: np.ndarray) -> np.ndarray:
    """Expected return per stock from cointegrated pairs closing their gaps (days x stocks)."""
    forecast = np.zeros(log_prices.shape[1])
    if PAIRS == "none":
        return forecast
    first, second = np.triu_indices(log_prices.shape[1], k=1)
    spreads = log_prices[:, second] - log_prices[:, first]
    p_values = spread_p_values(spreads)
    keep = passes(p_values, FDR_LEVEL) if PAIRS == "corrected" else p_values < 0.05
    for k in np.flatnonzero(keep):
        gap = spreads[:, k] - spreads[:, k].mean()
        speed = (gap[:-1] @ np.diff(gap)) / (gap[:-1] @ gap[:-1])   # negative when it reverts
        forecast[second[k]] += speed * gap[-1] / 2                  # each leg closes half
        forecast[first[k]] -= speed * gap[-1] / 2
    return forecast


def positions(prices: np.ndarray, pairs: np.ndarray, settings: Settings) -> np.ndarray:
    """Shares to hold tomorrow, given prices (instruments x days) and the pair forecast."""
    first = 0 if settings.trade_algo else 1
    returns = np.diff(np.log(prices[first:]), axis=1).T
    scale = returns.std(axis=0)
    x, y = returns[:-1] / scale, returns[1:] / scale

    lead_lag = np.linalg.solve(x.T @ x + settings.penalty * len(x) * np.eye(x.shape[1]), x.T @ y)
    if settings.rank:
        u, s, v = np.linalg.svd(lead_lag)
        lead_lag = (u[:, :settings.rank] * s[:settings.rank]) @ v[:settings.rank]
    forecast = (returns[-1] / scale) @ lead_lag + np.r_[0.0, pairs][first:] / scale

    covariance = ledoit_wolf(y - x @ lead_lag)[0]
    covariance += settings.shrinkage * np.trace(covariance) / len(covariance) * np.eye(len(covariance))
    direction = np.zeros(len(prices))
    direction[first:] = np.linalg.solve(covariance, forecast)
    return (LIMITS * np.sign(direction) / prices[:, -1]).astype(int)


def getMyPosition(prcSoFar: np.ndarray) -> np.ndarray:
    prices = np.asarray(prcSoFar, dtype=float)
    if prices.shape[1] < MIN_HISTORY:
        return np.zeros(len(prices), dtype=int)
    return positions(prices, pair_forecast(np.log(prices[1:]).T), Settings())
