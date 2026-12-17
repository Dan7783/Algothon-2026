"""Checks for the corrected cointegration screen behind the false-discovery post-mortem."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import repo_paths  # noqa: E402,F401

from cointegration_screen import passes, spread_p_values

@pytest.fixture(scope="module")
def prices():
    return pd.read_csv(ROOT / "prices.txt", sep=r"\s+")


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_p_values_match_statsmodels(prices):
    """The all-pairs shortcut must agree with statsmodels, pair by pair."""
    log_p = np.log(prices.to_numpy())[:1000]
    spreads = log_p[:, 21:41] - log_p[:, 1:21]
    expected = [adfuller(s, maxlag=1, autolag=None, regression="c")[1] for s in spreads.T]
    np.testing.assert_allclose(spread_p_values(spreads), expected, rtol=1e-6)


def test_screen_gives_the_twelve_pairs_in_the_strategy(prices):
    """The list hardcoded in four_sigmas_clean_pairs.py is what the screen returns."""
    names = list(prices.columns[1:])
    log_p = np.log(prices.to_numpy())[:1000, 1:]
    first, second = np.triu_indices(len(names), k=1)
    keep = passes(spread_p_values(log_p[:, second] - log_p[:, first]), 0.01)
    found = {"-".join(sorted((names[i], names[j]))) for i, j in zip(first[keep], second[keep])}
    source = (ROOT / "strategies" / "four_sigmas_clean_pairs.py").read_text(encoding="utf-8")
    listed = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                  if isinstance(node, ast.Assign) and node.targets[0].id == "CLEAN_PAIRS")
    assert found == {"-".join(sorted(pair.split("-"))) for pair in listed}
