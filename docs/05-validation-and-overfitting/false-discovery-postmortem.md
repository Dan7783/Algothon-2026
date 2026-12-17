# False-discovery post-mortem: which of our pairs were real?

> **Source:** written for this repository in December 2026, after the competition. Every number comes from
> [`experiments/_pair_fdr_postmortem.py`](../../experiments/_pair_fdr_postmortem.py) and is stored in
> [`auto_tuning_results/_pair_fdr_postmortem.json`](../../auto_tuning_results/_pair_fdr_postmortem.json).

## Result

Our pairs book held 88 of the 1,225 possible stock pairs. Benjamini–Hochberg correction at 1%, run on days 1–1000 only,
keeps 12 of the 88. On days 1001–1500, which the book had never seen:

| Pairs in the book | Count | P&L per day, 31–1000 | P&L per day, 1001–1500 | Change | Losing money after |
|---|---:|---:|---:|---:|---:|
| Pass the correction | 12 | \$434 | \$398 | −8% | 0 |
| Fail the correction | 76 | \$1,211 | \$315 | −74% | 22 |

Restricting the book to the 12 raises its official score on those days from 575 to 737. Also adding the signals together
instead of letting them outvote each other raises it to 1,006.

![Pairs that pass the correction kept earning, and the fixed book scores 1,006 against 575](../figures/pair-fdr-postmortem.png)

## The screen

Each test is an ADF test with a constant and one lag on the log-price spread, with the hedge ratio fixed at 1. ALGO is
excluded because it is a basket of the other 50. The code is in
[`cointegration_screen.py`](../../screening/cointegration_screen.py).

At p < 0.05, 101 of 1,225 pairs pass, and about 61 would pass by chance. To check that figure on this panel we
resampled whole days of returns 200 times, which keeps the correlations between stocks and removes any cointegration.
An average of 54 pairs still passed at p < 0.05 (90% range 29 to 92). After the correction the average was 0.005.

The 12 survivors are the seven protected pairs (AENO/NWIG, CTGI/EELT, EORC/NGTE, HETT/ULXY, HUXZ/ACAC, RTTH/NAYO and
SMAH/ILVX) plus ACIX/ITPA, ALUT/CCNS, BENI/MTNS, BLBT/FWWG and EAFC/MHRM. We had already found the first seven by
checking that cointegration persisted across sub-windows. The other five sat among the 81 ordinary pairs with a quarter
of the vote.

## Why our own correction missed this

[`pair_screener.py`](../../screening/pair_screener.py) did run Benjamini–Hochberg. It tested each pair on five separate 120-day
windows and pooled all 6,125 p-values, and nothing passed. We read that as the correction being too strict, labelled it
a diagnostic and selected on other criteria.

The correction was not too strict. The windows were too short for even a real pair to produce a small enough p-value:

| Screen | Tests | Pass p < 0.05 | Pass BH at 1% | Pass BH at 10% |
|---|---:|---:|---:|---:|
| Days 201–800 as five 120-day windows (our screener's layout) | 6,125 | 441 | 0 | 0 |
| Days 201–800 as one 600-day window | 1,225 | 84 | 9 | 14 |
| Last 120 days before day 1000 | 1,225 | 72 | 0 | 0 |
| Last 250 days | 1,225 | 83 | 0 | 1 |
| Last 500 days | 1,225 | 86 | 3 | 11 |
| Last 750 days | 1,225 | 102 | 11 | 15 |
| All 1,000 days | 1,225 | 101 | 12 | 16 |

Testing the same 600 days in one piece would have kept nine pairs at 1%. The short windows were meant to check
stability, and they did, but they could not also decide which pairs were real.

## What the failing pairs cost

[`four_sigmas_clean_pairs.py`](../../strategies/four_sigmas_clean_pairs.py) is the same book with a different list of
pairs. Voting, the ridge sleeve and the ALGO basket are untouched.

| Pairs in the book | 501–750 | 751–1000 | 1001–1500 | Sharpe, 1001–1500 | Daily gain over all 88, 1001–1500 |
|---|---:|---:|---:|---:|---:|
| All 88 | 1,058 | 986 | 575 | 5.32 | |
| **The 12 that pass** | **813** | **844** | **737** | **6.84** | **\$157 (95% interval \$55 to \$259)** |
| The 12 most profitable on days 31–1000 | 797 | 771 | 685 | 6.10 | \$108 (\$1 to \$216) |
| None | 528 | 577 | 503 | 4.40 | −\$67 (−\$198 to \$63) |
| The 76 that fail | 964 | 776 | 367 | 3.52 | −\$198 (−\$268 to −\$129) |

Intervals are from a block bootstrap of the daily differences with 10-day blocks.

* **The backtest pointed the other way.** On both earlier windows all 88 pairs beat the 12, so choosing on score would
  have kept the failing pairs.
* **The 76 failing pairs cost more than they earned.** They still made \$315 a day when each pair is counted on its own.
  Inside the book each stock takes one position, so their votes can override the ridge forecast, and the book did worse
  than with no pairs at all.
* **Fewer pairs explains part of the gain.** The 12 most profitable pairs also beat all 88. Eight of them are among the 12
  that pass, and the gap between the two sets is small enough to be chance.

## The fixed book

[`four_sigmas_fixed.py`](../../strategies/four_sigmas_fixed.py) keeps the two ideas in our book and changes how they are
used. In the original, a stock where pairs and ridge disagree goes to whichever has more votes, and the other signal is
thrown away. Here each signal forecasts tomorrow's return and the forecasts are added:

1. All 1,225 pairs are re-screened every day on past prices. Each pair that passes forecasts how much of its gap will
   close, half from each stock.
2. A ridge regression forecasts each return from yesterday's returns. Its matrix is cut to the strongest few patterns.
3. The sum goes through a shrunk covariance matrix to give one direction per instrument, traded at the full limit.

| Official score | 501–750 | 751–1000 | 1001–1500 | Sharpe, 1001–1500 | Daily gain over our book, 1001–1500 |
|---|---:|---:|---:|---:|---:|
| Our book | 1,058 | 986 | 575 | 5.32 | |
| **Fixed book** | **1,051** | **1,021** | **1,006** | **7.50** | **\$428 (95% interval \$243 to \$608)** |
| Fixed book, every pair with p < 0.05 | 701 | 868 | 704 | 5.40 | \$133 (−\$53 to \$316) |
| Fixed book, no pairs | 668 | 862 | 700 | 5.16 | \$131 (−\$73 to \$333) |

The correction is what makes the pairs useful. Adding every pair with p < 0.05 is worth 4 points on the unseen days, and
adding the corrected ones is worth 305.

**How the settings were chosen.** The fixed book has four: the ridge penalty (0.3), the number of patterns kept (5), the
covariance shrinkage (1.0) and whether to trade ALGO (yes).
[`_select_fixed_book.py`](../../experiments/_select_fixed_book.py) scores 64 combinations on days 501–1000 and takes the
best average. The winner also has the best average value of each setting on its own. On days 1001–1500 all 64 beat our
book: the lowest scores 751, the median 910 and the highest 1,031.

## What this does not show

* **It is hindsight.** We ran it after days 1001–1500 were released and after seeing the winning team's presentation,
  which corrected its own pair screen and added its pair and lead-lag forecasts together. The list of 12 and the settings
  of the fixed book use days 1–1000 only, but the idea and the options in the grid came later, so 737 and 1,006 are not
  out-of-sample scores for us.
* **Some of the decay is ordinary selection bias.** P&L on days 31–1000 helped choose the 76 pairs, so it overstates what
  they were worth.
* **Failing the correction does not prove a pair is noise.** It says we did not have the evidence to trade it at the
  weight we did.
* **This is synthetic data.** A few pairs appear to be strongly cointegrated by design, which is the case where a strict
  screen does best. Real equity pairs are rarely that clear.

## Reproduce

```bash
python experiments/_pair_fdr_postmortem.py                                  # every table and the figure, ~4 min
python experiments/_select_fixed_book.py                                    # how the fixed book was chosen, ~2 min
python eval.py --module four_sigmas_fixed --start 1001 --end 1500           # the 1,006
python eval.py --module four_sigmas_clean_pairs --start 1001 --end 1500     # the 737
python -m pytest -q tests/test_cointegration_screen.py                      # p-values, and the list of 12 pairs
```
