#!/usr/bin/env python
"""Choose the four settings of strategies/four_sigmas_fixed.py on days 501-1000 only.

Scores 64 combinations on days 501-750 and 751-1000, and picks the best average. Days
1001-1500 are scored afterwards, for every combination, to show that the result does not
depend on which one was picked. Writes auto_tuning_results/_fixed_book_selection.json.
Takes about two minutes.

Usage: python experiments/_select_fixed_book.py
"""
from __future__ import annotations

# repo-root bootstrap: experiments/ scripts import strategy modules from the root
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import repo_paths  # noqa: E402,F401

import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from four_sigmas_fixed import LIMITS, Settings, pair_forecast, positions

GRID = [Settings(*combo) for combo in itertools.product(
    (0.1, 0.3, 1.0, 1.52),      # penalty; 1.52 is the main book's
    (3, 5, 10, 0),              # rank
    (0.0, 1.0),                 # shrinkage
    (False, True))]             # trade ALGO
SELECTION = ((501, 750), (751, 1000))
UNSEEN = (1001, 1500)
COMMISSION = np.array([0.00002] + [0.0001] * 50)
OUT_JSON = _REPO_ROOT / "auto_tuning_results" / "_fixed_book_selection.json"

prices = pd.read_csv(_REPO_ROOT / "prices.txt", sep=r"\s+").to_numpy().T


def daily_pair_forecast(day):
    return pair_forecast(np.log(prices[1:, :day]).T)


def score(settings, pairs, start, end):
    """The official score, with the same accounting as eval.py."""
    held = np.zeros(len(prices))
    cash = value = fees = 0.0
    profits = []
    for day in range(start - 1, end + 1):
        today = prices[:, day - 1]
        target = held
        if day < end:
            limit = (LIMITS / today).astype(int)
            target = np.clip(positions(prices[:, :day], pairs[day], settings), -limit, limit)
        traded = target - held
        cash -= today @ traded + fees
        fees = (today * np.abs(traded)) @ COMMISSION
        held = target.astype(float)
        if day >= start:
            profits.append(cash + held @ today - value)
        value = cash + held @ today
    mean, std = np.mean(profits), np.std(profits)
    sharpe_sq = 250 * mean**2 / std**2
    return float(mean * sharpe_sq / (sharpe_sq + 1)) if mean > 0 else float(mean)


def score_all(args):
    settings, pairs = args
    return [score(settings, pairs, *window) for window in (*SELECTION, UNSEEN)]


def main():
    days = range(SELECTION[0][0] - 1, UNSEEN[1])
    with ProcessPoolExecutor() as pool:
        pairs = dict(zip(days, pool.map(daily_pair_forecast, days, chunksize=25)))
        scores = np.array(list(pool.map(score_all, ((s, pairs) for s in GRID))))
    average = scores[:, :2].mean(axis=1)
    best = int(np.argmax(average))
    if GRID[best] != Settings():
        raise RuntimeError(f"four_sigmas_fixed.py does not use the selected settings {GRID[best]}")

    rows = [{**s._asdict(), "501-750": round(a, 1), "751-1000": round(b, 1), "1001-1500": round(c, 1)}
            for s, (a, b, c) in zip(GRID, scores)]
    rows.sort(key=lambda r: r["501-750"] + r["751-1000"], reverse=True)
    unseen = scores[:, 2]
    top_ten = scores[np.argsort(-average)[:10], 2]
    summary = {
        "selected": GRID[best]._asdict(),
        "selected_scores": rows[0],
        "unseen_all_64": {"min": round(unseen.min(), 1), "median": round(float(np.median(unseen)), 1),
                          "max": round(unseen.max(), 1)},
        "unseen_top_10_by_selection": {"min": round(top_ten.min(), 1), "max": round(top_ten.max(), 1)},
        "average_selection_score_by_setting": {
            field: {str(v): round(float(np.mean([a for s, a in zip(GRID, average) if getattr(s, field) == v])))
                    for v in sorted({getattr(s, field) for s in GRID})}
            for field in Settings._fields},
    }
    OUT_JSON.write_text(json.dumps({"summary": summary, "combinations": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(rows).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
