# Algothon 2026: pairs trading and what survives unseen data

Our research for the **Susquehanna × UNSW FinTech Society Algothon 2026**. The task was to write one function that trades
51 synthetic instruments a day at a time, under position limits, commission and a Sharpe-penalised score.

Two of us built a statistical-arbitrage book around 88 cointegrated pairs, a set of tuners to fit it, and 100 research
reports along the way. The book scored 986 on the data we tuned on and 575 on the 500 days released after we froze it.
Afterwards we worked out why, and rebuilt it with the winning team's approach to score 1,006 on those same days.

## Post-mortem: which pairs were real?

There are 1,225 possible stock pairs, and testing them all at p < 0.05 lets about 61 through by chance. After the
competition we applied Benjamini–Hochberg correction at 1%, using days 1–1000 only. It keeps **12 of our 88 pairs**.

**How the correction works.** Rank all 1,225 pairs from lowest p-value to highest, and compare each with a bar of
1% × rank ÷ 1,225. Keep every pair down to the last one under its bar. The 12th pair has p = 0.000076 against a bar of
0.000098, so it stays. The 13th has p = 0.00027 against 0.00011, so it goes.

<p align="center"><img src="docs/figures/pair-fdr-postmortem.png" alt="Left: the 12 pairs that pass the correction kept earning on unseen data, and the 76 that fail lost 74% of their daily profit. Right: official score on unseen days is 1,006 for the fixed book, 737 with only the 12 that pass, 685 with the 12 best in the backtest, 575 with all 88, 503 with no pairs and 367 with the 76 that fail."></p>

| Pairs in the book | Days 501–750 | Days 751–1000 | **Days 1001–1500 (unseen)** |
|---|---:|---:|---:|
| All 88 | 1,058 | 986 | **575** |
| The 12 that pass | 813 | 844 | **737** |
| The 12 most profitable in the backtest | 797 | 771 | **685** |
| None | 528 | 577 | **503** |
| The 76 that fail | 964 | 776 | **367** |

* **The backtest preferred the wrong book.** All 88 pairs beat the 12 on both windows we tuned on. On unseen data the 12
  scored 28% higher.
* **The failing pairs did harm.** On unseen days, the book scored less with those 76 pairs than with no pairs at all.
* **We had run this correction and misread it.** Our screener tested each pair on five 120-day windows, and none of the
  6,125 tests passed. We decided the correction was too strict. The windows were too short: the same 600 days tested in
  one piece keep nine pairs.

## The fixed book

**Credit:** this follows the approach of the winning team, *im going to quit*, from the presentation they gave after the
competition. They corrected their pair screen this way and added their pair and lead-lag forecasts together. We rebuilt
that on our own book to find out what had gone wrong with ours.

[`four_sigmas_fixed`](strategies/four_sigmas_fixed.py) keeps the two ideas in our book, cointegrated pairs and a ridge
lead-lag model, and changes how they are used:

1. **Only corrected pairs.** It re-screens all 1,225 pairs every day on past prices and uses the ones that pass.
2. **Forecasts are added, not outvoted.** Each signal predicts tomorrow's return, and the predictions are summed.
3. **One portfolio.** The total goes through a covariance matrix, so related positions are sized together.

| Official score | Days 501–750 | Days 751–1000 | **Days 1001–1500 (unseen)** | Sharpe, 1001–1500 |
|---|---:|---:|---:|---:|
| Our book | 1,058 | 986 | **575** | 5.32 |
| **Fixed book** | **1,051** | **1,021** | **1,006** | **7.50** |
| Fixed book with every pair at p < 0.05 | 701 | 868 | **704** | 5.40 |
| Fixed book with no pairs | 668 | 862 | **700** | 5.16 |

* **It holds its score.** Our book lost 42% between days 751–1000 and the unseen days. The fixed book lost 1%.
* **The correction does the work.** Without it, adding pairs is worth almost nothing.
* **It was not tuned on the unseen days.** We chose its four settings from 64 combinations on days 501–1000. All 64 beat
  our book on days 1001–1500, with scores from 751 to 1,031.
* **It is still hindsight.** We built it, and picked which options to try, after those days were released.

Read the [full write-up](docs/05-validation-and-overfitting/false-discovery-postmortem.md), or reproduce it in about four
minutes with `python experiments/_pair_fdr_postmortem.py`.

## Results

Official scores, where score = mean daily P&L × SR² / (SR² + 1). Days 1001–1500 came out after the books marked † were
frozen, so for those it is a true out-of-sample test.

| Book | What it is | 501–750 | 751–1000 | **1001–1500** | Sharpe, 1001–1500 |
|---|---|---:|---:|---:|---:|
| [`four_sigmas`](strategies/four_sigmas.py) † | The main book: 88 pairs, a ridge lead-lag sleeve and an ALGO residual basket | 1,058 | 986 | **575** | 5.32 |
| [`latest_strategy`](strategies/latest_strategy.py) | Eight stable pairs on an optimal-stopping engine, nothing else | 409 | 346 | **314** | 6.10 |
| [`merged_ou`](strategies/merged_ou.py) | The main book with 35 pairs moved to the optimal-stopping engine | 772 | 917 | **486** | 4.52 |
| [`four_sigmas_clean_pairs`](strategies/four_sigmas_clean_pairs.py) | Post-mortem: the main book with only the 12 pairs that pass | 813 | 844 | **737** | 6.84 |
| [`four_sigmas_fixed`](strategies/four_sigmas_fixed.py) | Post-mortem: the fixed book | 1,051 | 1,021 | **1,006** | 7.50 |

## How the main book works

```mermaid
flowchart LR
    P[Prices] --> PA["88 pair agents<br/>Kalman hedge ratio, CUSUM breaks,<br/>entry and exit on the spread"]
    P --> RV["Ridge lead-lag forecast<br/>of next-day returns"]
    P --> AR["ALGO residual basket<br/>11 ALGO–stock pairs"]
    PA -->|"one vote per leg"| V{"Vote per stock"}
    RV -->|"weight 0.75"| V
    V -->|"winner takes the full $10k"| B[Positions]
    AR --> B
```

* **Pairs.** A Kalman filter tracks each pair's hedge ratio and a CUSUM test resets it after a structural break. Each
  pair votes on the direction of both its stocks.
* **Optimal-stopping engine.** The second engine fits an Ornstein–Uhlenbeck process to each spread and solves for the best
  entry threshold instead of tuning it (Zeng & Lee, 2014).
* **Tuning.** Sobol-seeded BIPOP-CMA-ES searches parameters against combinatorial purged cross-validation. A JAX rewrite
  of the backtest cut a tuning trial from about 1.5 s to 9 ms.
* **Checks.** New pairs had to beat placebo pairs tuned on the same budget, and the whole book was replayed on 1,594
  synthetic price histories.

More detail is in [docs/architecture.md](docs/architecture.md).

## What else we learned

1. **Selection by score does not survive, and selection by structure does.** Seven pairs chosen because their
   cointegration persisted kept 96% of their daily P&L on unseen data. The other 81 lost 69%.
2. **Every learned way of resolving conflicting signals failed.** One pair, one vote beat priority weights, expected-value
   models and gradient boosting on held-out data.
3. **A "bug" in the Kalman filter was doing useful work.** Fixing its noise setting tracked the hedge ratio better and
   traded worse, because a fast hedge ratio absorbs the spread you want to trade.
4. **We retracted our own best result.** A hybrid book scored 1,057 out of sample, but only because we had picked its
   pairs on that window.

All fourteen findings, with the evidence, are in [docs/findings.md](docs/findings.md).

## Run it

```bash
git clone https://github.com/Dan7783/Algothon-2026.git
cd Algothon-2026
pip install -r requirements.txt

python eval.py --module four_sigmas --start 1001 --end 1500         # our book on unseen days
python eval.py --module four_sigmas_fixed --start 1001 --end 1500   # the fixed book
python -m pytest -q tests
```

Use Python 3.12 or later, and run scripts from the repo root. The tuners and notebooks also need
`requirements-research.txt`.

| Folder | Contents |
|---|---|
| [`strategies/`](strategies/) | The trading books |
| [`screening/`](screening/) | Pair screening and verification |
| [`tuning/`](tuning/) | Parameter tuners and the JAX backtest |
| [`docs/`](docs/) | Findings, architecture and 100 research reports |
| [`experiments/`](experiments/), [`research/`](research/) | Scripts behind the reports |
| [`notebooks/`](notebooks/) | Eleven executed research notebooks |
| [`aggregation/`](aggregation/), [`overfit/`](overfit/) | Signal-combination methods and multiple-testing critical values |
| [`auto_tuning_results/`](auto_tuning_results/) | Saved outputs quoted in the reports |
| [`archive/`](archive/) | Earlier books and tuners, kept for reference |

`eval.py` is the organisers' scorer with window flags and distribution statistics added, and `prices.txt` is the
competition data. The original task and rules are in the
[starter repository](https://github.com/UNSW-FinTech-Society-IT/algothon26-starter-code).

Thanks to Susquehanna and the UNSW FinTech Society for running the competition.
