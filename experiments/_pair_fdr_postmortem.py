#!/usr/bin/env python
"""False-discovery post-mortem: which of our 88 pairs were real, and what did the rest cost?

1. Screen all 1,225 stock pairs for cointegration on days 1-1000, apply
   Benjamini-Hochberg, and compare the 88-pair book's passing and failing pairs
   on days 1001-1500, which were released after the book was frozen.
2. Repeat the screen on shorter windows, including the five 120-day windows
   pair_screener.py used, to see why our own correction found nothing.
3. Repeat it on resampled prices with no cointegration, to count false passes.
4. Score the book with the official eval.py when it holds all 88 pairs, only the 12
   that pass, the 12 that made the most money in the backtest, only the 76 that
   fail, and no pairs at all. Then score the fixed book, four_sigmas_fixed.py.

Writes auto_tuning_results/_pair_fdr_postmortem.json and
docs/figures/pair-fdr-postmortem.png. Takes about four minutes.

Usage: python experiments/_pair_fdr_postmortem.py
"""
from __future__ import annotations

# repo-root bootstrap: experiments/ scripts import strategy modules from the root
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

import json
import os
import re
import subprocess

import repo_paths  # noqa: E402,F401

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cointegration_screen import passes, spread_p_values

TRAIN_DAYS = 1000       # last day the screen may see
FDR_LEVEL = 0.01
WINDOWS = ((501, 750), (751, 1000), (1001, 1500))
NULL_DRAWS = 200
BOOTSTRAP_DRAWS, BOOTSTRAP_BLOCK = 20_000, 10

BOOK_PNL = _REPO_ROOT / "auto_tuning_results" / "_new_oos_decay.json"
OUT_JSON = _REPO_ROOT / "auto_tuning_results" / "_pair_fdr_postmortem.json"
OUT_FIGURE = _REPO_ROOT / "docs" / "figures" / "pair-fdr-postmortem.png"

prices = pd.read_csv(_REPO_ROOT / "prices.txt", sep=r"\s+")
names = list(prices.columns[1:])                    # column 0 is ALGO
log_prices = np.log(prices.to_numpy())[:, 1:]
first, second = np.triu_indices(len(names), k=1)
spreads = log_prices[:, second] - log_prices[:, first]


def split_book():
    """Split the 88-pair book by whether each pair passes, with P&L before and after day 1000."""
    keep = np.flatnonzero(passes(spread_p_values(spreads[:TRAIN_DAYS]), FDR_LEVEL))
    passed = {frozenset((names[first[k]], names[second[k]])) for k in keep}
    records = json.loads(BOOK_PNL.read_text())["records"]
    groups = {"pass": [r for r in records if frozenset(r["pair"].split("-")) in passed],
              "fail": [r for r in records if frozenset(r["pair"].split("-")) not in passed]}
    by_profit = sorted(records, key=lambda r: r["old_per_day"], reverse=True)
    pairs = {label: [r["pair"] for r in group] for label, group in groups.items()}
    pairs["most_profitable"] = [r["pair"] for r in by_profit[:len(groups["pass"])]]
    summary = {}
    for label, group in groups.items():
        before = sum(r["old_per_day"] for r in group)
        after = sum(r["new_per_day"] for r in group)
        summary[label] = {
            "pairs": len(group),
            "per_day_31_1000": round(before, 1),
            "per_day_1001_1500": round(after, 1),
            "change": round(after / before - 1, 3),
            "losing_after": sum(r["new_per_day"] < 0 for r in group),
        }
    return summary, pairs


def power_by_window():
    """How many pairs each screening window can detect."""
    rows = []
    for days in (120, 250, 500, 750, 1000):
        p = spread_p_values(spreads[TRAIN_DAYS - days:TRAIN_DAYS])
        rows.append({"screen": f"last {days} days", "tests": len(p),
                     "raw_5%": int((p < 0.05).sum()),
                     "bh_1%": int(passes(p, 0.01).sum()), "bh_10%": int(passes(p, 0.10).sum())})
    for label, starts, days in (("days 201-800, five 120-day windows", range(200, 800, 120), 120),
                                ("days 201-800, one 600-day window", [200], 600)):
        p = np.concatenate([spread_p_values(spreads[s:s + days]) for s in starts])
        rows.append({"screen": label, "tests": len(p), "raw_5%": int((p < 0.05).sum()),
                     "bh_1%": int(passes(p, 0.01).sum()), "bh_10%": int(passes(p, 0.10).sum())})
    return rows


def false_passes_without_cointegration():
    """Resample whole days of returns: correlations stay, cointegration goes."""
    rng = np.random.default_rng(0)
    returns = np.diff(log_prices[:TRAIN_DAYS], axis=0)
    raw, corrected = [], []
    for _ in range(NULL_DRAWS):
        walk = np.cumsum(returns[rng.integers(0, len(returns), len(returns))], axis=0)
        p = spread_p_values(walk[:, second] - walk[:, first])
        raw.append(int((p < 0.05).sum()))
        corrected.append(int(passes(p, FDR_LEVEL).sum()))
    low, high = np.percentile(raw, [5, 95])
    return {"draws": NULL_DRAWS, "raw_5%_mean": round(float(np.mean(raw)), 1),
            "raw_5%_range_90%": [int(low), int(high)],
            "bh_1%_mean": round(float(np.mean(corrected)), 3)}


def run_eval(module, settings, start, end):
    """Daily P&L, Sharpe and score from the official evaluator."""
    env = {**os.environ, **settings}
    out = subprocess.run(
        [_sys.executable, "eval.py", "--module", module, "--start", str(start), "--end", str(end)],
        cwd=_REPO_ROOT, env=env, capture_output=True, text=True, check=True).stdout
    daily = np.array([float(x) for x in re.findall(r"todayPL: \$(-?[\d.]+)", out)])
    sharpe = float(re.search(r"annSharpe\(PL\): (-?[\d.]+)", out).group(1))
    return daily, sharpe, float(re.search(r"^Score: (-?[\d.]+)", out, re.M).group(1))


def gain_interval(daily, baseline):
    """Mean daily gain over the baseline with a 95% block-bootstrap interval."""
    rng = np.random.default_rng(0)
    gain = daily - baseline
    starts = rng.integers(0, len(gain), (BOOTSTRAP_DRAWS, len(gain) // BOOTSTRAP_BLOCK, 1))
    days = (starts + np.arange(BOOTSTRAP_BLOCK)) % len(gain)
    means = gain[days].mean(axis=(1, 2))
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(gain.mean())), "ci_95%": [round(float(low)), round(float(high))]}


def score_books(pairs):
    def subset(names):
        return "four_sigmas_clean_pairs", {"PAIR_SUBSET": ",".join(names) or "none"}

    books = {
        "all_88": ("four_sigmas", {}),
        "pass_12": subset(pairs["pass"]),
        "most_profitable_12": subset(pairs["most_profitable"]),
        "no_pairs": subset([]),
        "fail_76": subset(pairs["fail"]),
        "fixed": ("four_sigmas_fixed", {"FIXED_BOOK_PAIRS": "corrected"}),
        "fixed_uncorrected": ("four_sigmas_fixed", {"FIXED_BOOK_PAIRS": "uncorrected"}),
        "fixed_no_pairs": ("four_sigmas_fixed", {"FIXED_BOOK_PAIRS": "none"}),
    }
    table = {}
    for start, end in WINDOWS:
        window = table[f"{start}-{end}"] = {}
        for label, (module, settings) in books.items():
            daily, sharpe, score = run_eval(module, settings, start, end)
            if label == "all_88":
                baseline = daily
            window[label] = {"score": score, "sharpe": sharpe,
                             "gain_per_day_over_all_88": gain_interval(daily, baseline)}
            print(f"  {start}-{end}  {label:<20} score {score:8.2f}  Sharpe {sharpe:.2f}")
    return table


def draw(book, scores):
    ink, muted, neutral = "#191919", "#666666", "#b8b8b8"
    real, noise = "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": ink})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), width_ratios=[1, 1.2])

    for label, color in (("fail", noise), ("pass", real)):
        g = book[label]
        ends = g["per_day_31_1000"], g["per_day_1001_1500"]
        shift = 25 if label == "pass" else -25
        left.plot([0, 1], ends, color=color, lw=2.5, marker="o", ms=9, clip_on=False)
        left.text(-0.06, ends[0], f"${ends[0]:,.0f}", ha="right", va="center", weight="bold")
        left.text(1.06, ends[1] + shift, f"${ends[1]:,.0f}", ha="left", va="center", weight="bold")
        left.text(0.04, ends[0] + (-120 if label == "pass" else 45),
                  f"{g['pairs']} pairs {label} the correction", ha="left")
    left.set(xlim=(-0.3, 1.3), ylim=(0, 1400), xticks=[0, 1],
             xticklabels=["Days 31–1000\n(used for selection)", "Days 1001–1500\n(unseen)"],
             yticks=[])
    left.set_title("Only the pairs that pass kept earning\nP&L per day from each group of pairs",
                   loc="left", fontsize=12)

    unseen = scores["1001-1500"]
    bars = (("fixed", "Fixed book", real), ("pass_12", "Only the 12 that pass", real),
            ("most_profitable_12", "Only the 12 best in the backtest", neutral),
            ("all_88", "Our book, all 88 pairs", neutral), ("no_pairs", "No pairs", neutral),
            ("fail_76", "Only the 76 that fail", noise))
    for row, (label, text, color) in enumerate(bars):
        value = unseen[label]["score"]
        right.barh(row, value, height=0.58, color=color)
        right.text(value + 13, row, f"{value:,.0f}", va="center", weight="bold")
    right.set(yticks=range(len(bars)), yticklabels=[text for _, text, _ in bars], xticks=[],
              xlim=(0, 1120))
    right.invert_yaxis()
    right.set_title(f"Fixing the book takes it from {unseen['all_88']['score']:,.0f} to "
                    f"{unseen['fixed']['score']:,.0f}\n"
                    "Official score on days 1001–1500", loc="left", fontsize=12)

    for ax in (left, right):
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    left.spines["bottom"].set_visible(True)
    left.spines["bottom"].set_color("#bdbdbd")
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT_FIGURE, dpi=150)
    plt.close(fig)


def main():
    p = spread_p_values(spreads[:TRAIN_DAYS])
    screen = {"pairs": len(p), "raw_5%": int((p < 0.05).sum()),
              "expected_by_chance": round(0.05 * len(p)), "bh_1%": int(passes(p, FDR_LEVEL).sum())}
    print(f"Screen, days 1-{TRAIN_DAYS}: {screen}")
    book, pairs = split_book()
    print(f"88-pair book: pass {book['pass']}\n              fail {book['fail']}")
    power = power_by_window()
    print(pd.DataFrame(power).to_string(index=False))
    null = false_passes_without_cointegration()
    print(f"No-cointegration resamples: {null}")
    scores = score_books(pairs)
    OUT_JSON.write_text(json.dumps({"screen": screen, "book": book, "pairs_passing": pairs["pass"],
                                    "power": power, "null": null, "scores": scores}, indent=2) + "\n")
    draw(book, scores)
    print(f"Wrote {OUT_JSON.relative_to(_REPO_ROOT)} and {OUT_FIGURE.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    main()
