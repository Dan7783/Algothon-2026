#!/usr/bin/env python
"""False-discovery post-mortem: which of our 88 pairs were real, and what did it cost?

1. Screen all 1,225 stock pairs for cointegration on days 1-1000, apply
   Benjamini-Hochberg, and compare the 88-pair book's passing and failing pairs
   on days 1001-1500, which were released after the book was frozen.
2. Repeat the screen on shorter windows, including the five 120-day windows
   pair_screener.py used, to see why our own correction found nothing.
3. Repeat it on resampled prices with no cointegration, to count false passes.
4. Score the submission with and without the pairs added to its forecast, using
   the official eval.py (random_strat1.py vs random_strat1_pairs.py).

Writes auto_tuning_results/_pair_fdr_postmortem.json and
docs/figures/pair-fdr-postmortem.png. Takes about seven minutes.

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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from random_strat1_pairs import spread_p_values

TRAIN_DAYS = 1000       # last day the screen may see
FDR_LEVEL = 0.01
WINDOWS = ((501, 750), (751, 1000), (1001, 1500))
# label -> (module, PAIR_FDR_LEVEL)
VARIANTS = {
    "submission": ("random_strat1", "0.01"),
    "uncorrected": ("random_strat1_pairs", "none"),
    "fdr_0.1%": ("random_strat1_pairs", "0.001"),
    "fdr_1%": ("random_strat1_pairs", "0.01"),
    "fdr_5%": ("random_strat1_pairs", "0.05"),
    "fdr_10%": ("random_strat1_pairs", "0.10"),
}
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


def passes(p_values, level):
    return multipletests(p_values, alpha=level, method="fdr_bh")[0]


def split_book():
    """Passing and failing pairs of the 88-pair book, before and after day 1000."""
    keep = np.flatnonzero(passes(spread_p_values(spreads[:TRAIN_DAYS]), FDR_LEVEL))
    passed = {frozenset((names[first[k]], names[second[k]])) for k in keep}
    records = json.loads(BOOK_PNL.read_text())["records"]
    result = {"pairs_passing": sorted("-".join(sorted(p)) for p in passed)}
    for label, wanted in (("pass", True), ("fail", False)):
        group = [r for r in records if (frozenset(r["pair"].split("-")) in passed) == wanted]
        before = sum(r["old_per_day"] for r in group)
        after = sum(r["new_per_day"] for r in group)
        result[label] = {
            "pairs": len(group),
            "per_day_31_1000": round(before, 1),
            "per_day_1001_1500": round(after, 1),
            "change": round(after / before - 1, 3),
            "losing_after": sum(r["new_per_day"] < 0 for r in group),
        }
    return result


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


def run_eval(module, level, start, end):
    """Daily P&L, Sharpe and score from the official evaluator."""
    out = subprocess.run(
        [_sys.executable, "eval.py", "--module", module, "--start", str(start), "--end", str(end)],
        cwd=_REPO_ROOT, env={**os.environ, "PAIR_FDR_LEVEL": level},
        capture_output=True, text=True, check=True).stdout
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


def score_variants():
    table, unseen_daily = {}, {}
    for start, end in WINDOWS:
        window = table[f"{start}-{end}"] = {}
        for label, (module, level) in VARIANTS.items():
            daily, sharpe, score = run_eval(module, level, start, end)
            if label == "submission":
                baseline = daily
            window[label] = {"score": score, "sharpe": sharpe,
                             "gain_per_day": gain_interval(daily, baseline)}
            unseen_daily[label] = daily             # the last window is 1001-1500
            print(f"  {start}-{end}  {label:<12} score {score:8.2f}  Sharpe {sharpe:.2f}")
    return table, unseen_daily


def draw(book, scores, daily):
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    real, noise = "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": ink,
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.4), width_ratios=[1, 1.35])

    for label, color, text in (("fail", noise, "fail the correction"),
                               ("pass", real, "pass the correction")):
        g = book[label]
        ends = g["per_day_31_1000"], g["per_day_1001_1500"]
        left.plot([0, 1], ends, color=color, lw=2.5, marker="o", ms=9, clip_on=False)
        left.text(-0.06, ends[0], f"${ends[0]:,.0f}", ha="right", va="center", weight="bold")
        above = label == "pass"
        left.text(1.06, ends[1] + (25 if above else -25), f"${ends[1]:,.0f}", ha="left",
                  va="center", weight="bold")
        left.text(0.04, ends[0] + (-120 if above else 45), f"{g['pairs']} pairs {text}", ha="left")
    left.set(xlim=(-0.3, 1.3), ylim=(0, 1400), xticks=[0, 1],
             xticklabels=["Days 31–1000\n(used for selection)", "Days 1001–1500\n(unseen)"],
             yticks=[])
    left.set_title("Only the pairs that pass kept earning\nBook P&L per day", loc="left", fontsize=12)

    days = np.arange(1001, 1501)
    for label, color, text, shift in (
            ("fdr_1%", real, "corrected pairs added", 0),
            ("submission", muted, "submission alone", 11),
            ("uncorrected", noise, "uncorrected pairs added", -11)):
        total = np.cumsum(daily[label]) / 1000
        right.plot(days, total, color=color, lw=2)
        score = scores["1001-1500"][label]["score"]
        right.text(1510, total[-1] + shift, f"{score:,.0f}", va="center", weight="bold")
        right.text(1564, total[-1] + shift, text, va="center")
        right.plot(1500, total[-1], "o", color=color, ms=6, clip_on=False)
    right.set(xlim=(1001, 1500), ylim=(0, None), xlabel="Day")
    right.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}k" if v else "$0")
    right.grid(axis="y", color=grid, lw=0.8)
    right.set_axisbelow(True)
    right.set_title("Pairs help the submission only after correction\n"
                    "Cumulative P&L on days 1001–1500, with official score", loc="left", fontsize=12)

    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT_FIGURE, dpi=150)
    plt.close(fig)


def main():
    p = spread_p_values(spreads[:TRAIN_DAYS])
    screen = {"pairs": len(p), "raw_5%": int((p < 0.05).sum()),
              "expected_by_chance": round(0.05 * len(p)), "bh_1%": int(passes(p, FDR_LEVEL).sum())}
    print(f"Screen, days 1-{TRAIN_DAYS}: {screen}")
    book = split_book()
    print(f"88-pair book: pass {book['pass']}\n              fail {book['fail']}")
    power = power_by_window()
    print(pd.DataFrame(power).to_string(index=False))
    null = false_passes_without_cointegration()
    print(f"No-cointegration resamples: {null}")
    scores, daily = score_variants()
    OUT_JSON.write_text(json.dumps({"screen": screen, "book": book, "power": power,
                                    "null": null, "scores": scores}, indent=2) + "\n")
    draw(book, scores, daily)
    print(f"Wrote {OUT_JSON.relative_to(_REPO_ROOT)} and {OUT_FIGURE.relative_to(_REPO_ROOT)}")


if __name__ == "__main__":
    main()
