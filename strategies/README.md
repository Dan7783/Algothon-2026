# Strategies

Each file is a complete book that `eval.py` can score:

```bash
python eval.py --module four_sigmas --start 1001 --end 1500
```

| File | What it is |
|---|---|
| [`four_sigmas.py`](four_sigmas.py) | The main book: 88 pairs, a ridge lead-lag sleeve and an ALGO residual basket |
| [`four_sigmas_clean_pairs.py`](four_sigmas_clean_pairs.py) | Post-mortem: the main book with only the 12 pairs that pass false-discovery correction |
| [`four_sigmas_fixed.py`](four_sigmas_fixed.py) | Post-mortem: the fixed book, with corrected pairs and forecasts added instead of voting |
| [`four_sigmas_ev.py`](four_sigmas_ev.py), [`four_sigmas_moneyness.py`](four_sigmas_moneyness.py), [`four_sigmas_daily_moneyness.py`](four_sigmas_daily_moneyness.py), [`four_sigmas_asset_moneyness.py`](four_sigmas_asset_moneyness.py) | Rejected ways of resolving conflicting signals |
| [`testbedv3.py`](testbedv3.py) | Optimal-stopping engine for a single pair |
| [`latest_strategy.py`](latest_strategy.py) | Eight stable pairs on that engine |
| [`merged_ou.py`](merged_ou.py), [`merged_strategy.py`](merged_strategy.py), [`stable8_ou.py`](stable8_ou.py) | Hybrids of the main book and the optimal-stopping engine |
| [`frozen_book.py`](frozen_book.py), [`frozen_book_latest.py`](frozen_book_latest.py) | Frozen copies of the main book, used as baselines for the hybrids |
| [`algo_combo_ic_sleeve.py`](algo_combo_ic_sleeve.py) | A sleeve that trades ALGO against weighted stock signals |

Some reports call the frozen copies "the friend book". That was Daniel's working name for Alex's main book.
