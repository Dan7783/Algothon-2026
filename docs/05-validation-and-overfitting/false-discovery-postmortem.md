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

The final submission, `random_strat1`, traded no pairs at all. Adding the corrected pairs to its forecast raises its
official score on days 1001–1500 from 724 to 1,032. Adding every pair with p < 0.05 leaves it at 726.

![Pairs that pass the correction kept earning, and they lift the submission](../figures/pair-fdr-postmortem.png)

## The screen

Each test is an ADF test with a constant and one lag on the log-price spread, with the hedge ratio fixed at 1. ALGO is
excluded because it is a basket of the other 50.

At p < 0.05, 101 of 1,225 pairs pass, and about 61 would pass by chance. To check that figure on this panel we
resampled whole days of returns 200 times, which keeps the correlations between stocks and removes any cointegration.
An average of 54 pairs still passed at p < 0.05 (90% range 29 to 92). After the correction the average was 0.005.

The 12 survivors are the seven protected pairs (AENO/NWIG, CTGI/EELT, EORC/NGTE, HETT/ULXY, HUXZ/ACAC, RTTH/NAYO and
SMAH/ILVX) plus ACIX/ITPA, ALUT/CCNS, BENI/MTNS, BLBT/FWWG and EAFC/MHRM. We had already found the first seven by
checking that cointegration persisted across sub-windows. The other five sat among the 81 ordinary pairs with a quarter
of the vote.

## Why our own correction missed this

[`pair_screener.py`](../../pair_screener.py) did run Benjamini–Hochberg. It tested each pair on five separate 120-day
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

## Adding the pairs to the submission

[`random_strat1_pairs.py`](../../random_strat1_pairs.py) is the submission with one change. Each day it repeats the
screen on all past prices, and for each pair that passes it estimates how fast the spread reverts. It adds the expected
move to the ridge forecast, half to each leg, before the Markowitz solve. Risk model, sizing and hysteresis are
untouched.

| Official score | 501–750 | 751–1000 | 1001–1500 | Sharpe, 1001–1500 |
|---|---:|---:|---:|---:|
| Submission alone | 766 | 924 | 724 | 5.24 |
| + pairs with p < 0.05, uncorrected | 722 | 876 | 726 | 5.67 |
| + pairs passing BH at 0.1% | 972 | 1,041 | 1,013 | 7.48 |
| **+ pairs passing BH at 1%** | **1,061** | **1,025** | **1,032** | **7.60** |
| + pairs passing BH at 5% | 1,108 | 1,000 | 1,044 | 7.77 |
| + pairs passing BH at 10% | 1,116 | 1,000 | 1,046 | 7.96 |

The exact level hardly matters, but having a correction does. At 1%, the gain over the submission on days 1001–1500 is
\$300 a day, with a 95% block-bootstrap interval of \$156 to \$449. On days 501–750 it is \$287 (\$160 to \$420). On
days 751–1000 it is \$98, and that interval includes zero (−\$62 to \$259).

## What this does not show

* **It is hindsight.** We ran it after days 1001–1500 were released and after seeing the winning team's presentation,
  which corrected its pair screen and added pair and lead-lag forecasts together. The code here is our own, but the idea
  of testing this combination was theirs. The daily re-screen uses past prices only, yet 1,032 is not an out-of-sample
  score for us.
* **The 12/76 split is cleaner than the score.** The screen sees days 1–1000 only, and the book's trades were frozen
  before the new data arrived. The drop in the 76 pairs also includes ordinary selection bias, because their P&L on days
  31–1000 helped choose them.
* **Failing the correction does not prove a pair is noise.** The 76 pairs still earned \$315 a day in total. The test
  says we did not have the evidence to trade them at the weight we did.
* **This is synthetic data.** A few pairs appear to be strongly cointegrated by design, which is the case where a strict
  screen does best. Real equity pairs are rarely that clear.

## Reproduce

```bash
python experiments/_pair_fdr_postmortem.py                                  # every table and the figure, ~7 min
python eval.py --module random_strat1_pairs --start 1001 --end 1500         # the 1,032
python -m pytest -q tests/test_random_strat1_pairs.py                       # p-values against statsmodels
```
