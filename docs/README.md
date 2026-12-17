# Research reports

100 reports from the competition and one post-mortem written afterwards, grouped by theme.

- [What we learned](findings.md): the fourteen main findings, with links to the evidence
- [How the strategies and tuners work](architecture.md)
- [Papers and references](references.md)

Windows used throughout: days **1–250** warm-up, **251–500** training, **501–750** validation that we reused until it
stopped being a holdout, **751–1000** released mid-competition, **1001–1500** unseen. Each report opens with its
original path in our working repository.

## Literature briefs (papers)

| Report | Summary |
|---|---|
| [Multi-signal overfitting (Novy-Marx 2015)](literature/novy-marx-multisignal-brief.md) | Full restatement of *Backtesting Strategies Based on Multiple Signals*: signing signals in-sample is overfitting even with no selection. Best k-of-n ≈ best 1 of nᵏ. Critical-value formulas (with a typo fix to the paper's eq. 37) and the k ≈ n/2 result. Implemented in `overfit/critical_values.py`. |
| [Model-free signal aggregation](literature/model-free-aggregation-brief.md) | Critical read of seven aggregators (equal, weighted, softmax, mean-variance, binary/continuous Kelly, running count). The headline is a best-of-224 selection, softmax β is unit-dependent (pure argmax on dollar PnL), and two formula/code mismatches. Adapted to Algothon: leverage-sweep and conviction experiments (finding 5). |
| [Signal-overlap brief assessment](literature/signal-overlap-brief-assessment.md) | Tests an external "signal overlap" brief against the book: 67 effective bets, not 12. The real issue is vote dictatorship, and equal votes fix it. Reading-list triage (Grinold–Kahn, Meucci, RMT, Condorcet juries, Avellaneda–Lee, DSR). |

## 01 · Data and market structure

| Report | Summary |
|---|---|
| [Generator forensics](01-data-and-market-structure/generator-forensics.md) | Quantisation, near-Gaussian returns, weak ARCH/autocorrelation, 3 factors above the MP edge, beta drift, and which pairs look imposed. |
| [RNG seed-recovery attempt](01-data-and-market-structure/rng-seed-recovery-attempt.md) | 23.6M hypotheses over PCG64/MT19937 seeds. Nothing beats its own noise ceiling, and it cannot work in principle. |
| [Seasonality & reversal](01-data-and-market-structure/seasonality-and-reversal.md) | No 250-day season. Regime drift and the winner's curse explain the leaderboard fall. Flip-at-extremes rejected. A rolling OU reversion gate helps test. |
| [Pair correlation by year](01-data-and-market-structure/pair-correlation-by-year.md) | Return correlation for all 88 book pairs across four 250-day years, ranked by degradation. |
| [Market-beta exposure](01-data-and-market-structure/market-beta-exposure.md) | The book is market-neutral at the PnL level (t < 1, R² < 0.4%). Hedging is worth +0.03 score. |

## 02 · Pair discovery and cointegration

| Report | Summary |
|---|---|
| [All-pair spread scores](02-pair-discovery/all-pair-spread-scores.md) | Causal all-pair spread-score research across the 1,225-pair universe. |
| [Short-regime analysis](02-pair-discovery/short-regime-analysis.md) | Short-window cointegration and row-hub analysis: are transient pairs tradeable? |
| [Kalman-stationary pairs](02-pair-discovery/kalman-stationary-pairs.md) | Sticky-Kalman residual ADF and half-life screen: 50 pass (16 stable, 34 adaptive). |
| [Johansen on the Kalman network](02-pair-discovery/johansen-kalman-network.md) | Bivariate (20/50) and basket (15/17) Johansen ranks, including the SMAH–EORC–NGTE–ILVX hub. |
| [Johansen, all pairs](02-pair-discovery/johansen-all-pairs.md) · [I(1)-screened](02-pair-discovery/johansen-all-pairs-i1.md) · [strict I(1)](02-pair-discovery/johansen-all-pairs-i1-strict.md) | 233/1,225 rank ≥ 1 naively, inflated by near-stationary names. 100/946 after an I(1) screen and 67/780 after a strict ADF + KPSS screen. |
| [Pair-structure audit](02-pair-discovery/pair-structure-audit.md) | Train-only audit of the 310-pair testbed: fixed-β, adaptive-β and segmented cointegration paths. 8 retained. |
| [Correlation + CUSUM screen](02-pair-discovery/correlation-cusum-screen.md) | Walk-forward correlation and break-count screen (no ADF gate): 71 of 310 kept, including all 8 strict pairs. |
| [Pair clusters](02-pair-discovery/pair-clusters.md) · [basket backtest](02-pair-discovery/pair-cluster-basket-backtest.md) | 23 triangles in the pair graph, only 2 robust triples. Replacing pairs with cluster baskets loses 109 points. |
| [Restored pairs: walk-forward](02-pair-discovery/restored-pairs-walkforward.md) · [annual](02-pair-discovery/restored-pairs-annual-walkforward.md) | Seven restored pairs under singular and annual expanding walk-forward, with a correlation-gate diagnostic. |
| [Removed-pair investigation](02-pair-discovery/removed-pair-investigation.md) | Were pairs removed on exposed data really bad? Mostly mixed or unstable. |
| [Pair prune (leave-one-out)](02-pair-discovery/pair-prune-leave-one-out.md) | Marginal contribution of every pair: keep / dead / harmful / train-only / test-only. Marginals are not additive. |
| [MDGI/HTRK investigation](02-pair-discovery/mdgi-htrk-investigation.md) | 0 of 87,480 configs improve it. It is not a designed pair, and only 7 of 1,225 pairs are. |
| [NAYO/SRTX investigation](02-pair-discovery/nayo-srtx-investigation.md) | The candidate fix was really removing the ADF gate. A through-origin β converges to the log-price ratio. |
| [AENO/NWIG retune proof](02-pair-discovery/aeno-nwig-retune-proof.md) | 120,960-candidate grid with Pareto, four-block and neighbourhood-smoothed robustness checks. |
| Pair-seed explorer: [RTTH/NAYO](02-pair-discovery/pair-seed-explorer/rtth-nayo.md) · [CCNS/SRTX](02-pair-discovery/pair-seed-explorer/ccns-srtx.md) · [CTGI/EELT](02-pair-discovery/pair-seed-explorer/ctgi-eelt.md) · [HETT/ULXY](02-pair-discovery/pair-seed-explorer/hett-ulxy.md) · [HRET/CTGI](02-pair-discovery/pair-seed-explorer/hret-ctgi.md) · [HUXZ/ACAC](02-pair-discovery/pair-seed-explorer/huxz-acac.md) | Per-pair robust seed decisions: interpretable thresholds on train plateaus, tail metrics, portfolio replay. |

## 03 · Kalman / CUSUM filter

| Report | Summary |
|---|---|
| [Staged tuning](03-kalman-cusum-filter/staged-tuning.md) | Identify noise, then q, then CUSUM, against statistical criteria. R = 1 turns out to be a regulariser (finding 7). |
| [Filter simplification](03-kalman-cusum-filter/filter-simplification.md) | Can covariance inflation replace the adapt burst? No (different targets), but `cov_inflate` itself is inert. |
| [Slim book](03-kalman-cusum-filter/slim-book.md) | 18 of 29 config fields were constants. Dead variance-CUSUM branch. Pruning and slimming applied. |
| [Dead pair rows](03-kalman-cusum-filter/dead-pair-rows.md) | Disabled rows were still steering conflicts through hub penalties. Penalties frozen explicitly. |
| [PairSegFilter tuning](03-kalman-cusum-filter/pairseg-kalman-tuning.md) | Prequential multi-horizon hedge-error loss. The one-SE rule prefers sticky β and few cuts. |
| [Multi-pair dashboard](03-kalman-cusum-filter/multi-pair-dashboard.md) | Snap and adapt statistics and β paths across 12 pairs. |
| [PairSegFilter walk-forward](03-kalman-cusum-filter/pairseg-walkforward.md) | 5-offset walk-forward of the filter-driven pair strategy. 11 of 13 pairs are positive on average. |
| [CUSUM ARL calibration](03-kalman-cusum-filter/cusum-arl-calibration.md) · [injection test](03-kalman-cusum-filter/cusum-injection-test.md) · [SMAH/NGTE validation](03-kalman-cusum-filter/smah-ngte-kalman-validation.md) | The first change-detection stack: in-control run length vs h, detection delay on injected breaks, innovation whiteness. |
| [OU signal-scale fix](03-kalman-cusum-filter/ou-signal-scale-fix.md) | The units bug that silently disabled 13 of 21 pairs (finding 8). |
| [ADF gate necessity](03-kalman-cusum-filter/adf-gate-necessity.md) | Per-pair tuning can replace the ADF gate's trade selection but not its capacity rationing. |

## 04 · Books and sleeves

| Report | Summary |
|---|---|
| [Fifty pairs](04-books-and-sleeves/fifty-pairs.md) | 16 stable (gateless) + 34 adaptive (CUSUM) books. Stable labels validated, and an allocation bug that unhedged legs was fixed. |
| [Entry timing](04-books-and-sleeves/entry-timing-analysis.md) | Low-z entries are the engine (92% win). Late entry and graded sizing both lose. |
| [Pair books](04-books-and-sleeves/pair-books.md) | Uniform, zero-fitted adaptive-β books vs per-pair tuned (train/test ratio 1.4 vs 2.9). |
| [Robust hybrid](04-books-and-sleeves/robust-hybrid.md) · [adaptive v2](04-books-and-sleeves/robust-hybrid-adaptive-v2.md) | Ordered-sleeve hybrid (atlas → lead-lag → ridge → discovery) and conservative pair-local controls. |
| [Execution audit](04-books-and-sleeves/execution-audit.md) | Exact counterfactuals: zero commission is worth +30 and 5 bp costs about −120. The share-rounding upper bound is negligible. |
| [Factor exposure](04-books-and-sleeves/factor-exposure.md) | Sharpe ~9, max drawdown ~\$5–7k, hit rate ~72–75%. Raising pair/ridge/ALGO exposure does not dominate. |
| [Weak block 851–950](04-books-and-sleeves/weak-block-851-950-attribution.md) | Descriptive attribution of the weakest block: the ridge sleeve went negative while pairs held. |

## 05 · Validation and overfitting

| Report | Summary |
|---|---|
| [False-discovery post-mortem](05-validation-and-overfitting/false-discovery-postmortem.md) | Written after the competition. 12 of 88 pairs pass Benjamini–Hochberg and held up on unseen days. Why our own correction found nothing, and what the failing pairs cost, and the fixed book. |
| [Validation protocol](05-validation-and-overfitting/validation-protocol.md) | The pre-registered rules adopted after 878 → 599 (finding 3). |
| [Overfit reduction](05-validation-and-overfitting/overfit-reduction.md) | Where the ~235 fitted numbers live and which earn. A shared config keeps the floor with 4× fewer parameters. |
| [Per-pair tuning verdict](05-validation-and-overfitting/per-pair-tuning-verdict.md) | Strict prospective test: +14.0 train, −15.5 held-out. Not applied. |
| [Simple vs complex](05-validation-and-overfitting/simple-vs-complex.md) | An honest accounting of score-mining, plus a 161-line structural rebuild as the control. |
| [Synthetic null testing](05-validation-and-overfitting/synthetic-null-testing.md) | 1,594 synthetic paths: null p ≈ 0.002, horizon decomposition, positive control, phase surrogates, and the pinned-endpoint artefact. |
| [Top-30 OOS decay](05-validation-and-overfitting/top30-oos-decay.md) | Testbed v2 lost 51% OOS. Conflict blocking and RTTH concentration diagnosed pair by pair. |
| [Pareto pair tuning](05-validation-and-overfitting/pareto-pair-tuning.md) | Per-pair train/test Pareto tuning (test used explicitly, so not a holdout) and a portfolio audit. |
| [Train/test balance](05-validation-and-overfitting/train-test-balance.md) | Pairs are train-heavy and ridge makes the book test-heavy. Forcing more train trading hurts test. |

## 06 · OU engine and tuning

| Report | Summary |
|---|---|
| [OU engine diagnosis](06-ou-engine-and-tuning/ou-engine-diagnosis.md) | The main writeup of the OU migration: per-pair results, conflict modes, exit modes, the retracted 1057, standalone engine comparison, ML conflicts, κ/σ priority studies (finding 10). |
| [Baseline book reference](06-ou-engine-and-tuning/baseline-book-reference.md) | Diff notes between the two frozen pairs-book snapshots. |
| [Pair screen: train](06-ou-engine-and-tuning/pair-screen-train.md) · [OOS re-run](06-ou-engine-and-tuning/pair-screen-oos.md) | Universe-wide regime-aware screen output, with per-window evidence heat maps. |
| [Pair verification](06-ou-engine-and-tuning/pair-verification.md) | Null model, FDR, OOS consistency, placebo cohort and DSR. Keep/review/reject verdicts. |
| [OU winners table](06-ou-engine-and-tuning/ou-winners-table.md) | The 31 pairs where the tuned OU engine beat z-bands on desired OOS PnL (and the 45 where it lost). |
| [OU additions to four_sigmas](06-ou-engine-and-tuning/ou-additions-to-four-sigmas.md) · [margin grid](06-ou-engine-and-tuning/ou-additions-margin-grid.md) | Which hybrid ideas port back to the pairs book: only a 0.15–0.25 consensus margin passes all four halves. |

## 07 · Signal overlap and conflict resolution

| Report | Summary |
|---|---|
| [Overlap verdict](07-signal-overlap-and-conflicts/overlap-verdict.md) | Pair/ridge combination layer: nothing ships. Double coverage is what lets the book hold 43.5 instruments at full size. |
| [Conflict ML: GBM deep dive](07-signal-overlap-and-conflicts/conflict-ml-gbm-deepdive.md) | Why the gradient-boosted arbitrator cannot be regularised into working: ceiling, requirement, learnability, and the forecast-combination puzzle. |
| [Vote deadlocks: final](07-signal-overlap-and-conflicts/vote-deadlock-final-report.md) · [mechanism](07-signal-overlap-and-conflicts/vote-deadlock-mechanism.md) · [controls](07-signal-overlap-and-conflicts/vote-deadlock-controls.md) | 55 abstention, hysteresis and continuous-aim resolvers tested. Equal-vote abstention stays. |
| [Deadlock accounting](07-signal-overlap-and-conflicts/deadlock-accounting.md) · [opportunity](07-signal-overlap-and-conflicts/deadlock-opportunity.md) · [ridge barbell](07-signal-overlap-and-conflicts/deadlock-ridge-barbell.md) | About 3 exact pair-vote ties per day. Ridge fills are worth +38 to +57 score, while sub-threshold ridge direction is not significant against randomisation. |
| [Whole-vector EV](07-signal-overlap-and-conflicts/whole-vector-ev.md) | +109 on validation but −40 held-out. About 290 learned scalars, and predicted-vs-realised correlation was only 0.02–0.08. |
| [Moneyness combiner](07-signal-overlap-and-conflicts/moneyness-combiner.md) · [daily](07-signal-overlap-and-conflicts/daily-moneyness-combiner.md) · [per-asset](07-signal-overlap-and-conflicts/asset-moneyness.md) | Parameter-light dollar-opportunity combiners. A horizon mismatch makes them pair-dominant, and they are unstable across blocks. |
| [Adaptive EV pair filter](07-signal-overlap-and-conflicts/adaptive-ev-pair-filter.md) | EWMA + CUSUM "which combiner is better" gates lag the regime: −61.7 OOS. |
| [Overlap black-box ML](07-signal-overlap-and-conflicts/overlap-blackbox-ml.md) | Identity-free conflict router: validation AUC < 0.5, not accepted. |
| [Winning-pair hedge: development](07-signal-overlap-and-conflicts/winning-pair-hedge-development.md) · [held-out](07-signal-overlap-and-conflicts/winning-pair-hedge-heldout.md) | Enforcing complete hedged pairs costs −190 held-out. Half-hedged double coverage is worth more than hedge purity. |
| [Pair hedge execution](07-signal-overlap-and-conflicts/pair-hedge-execution.md) | About 38–41% of live pair events have a flipped leg, yet every "properly hedged" allocator scores lower. |

## 08 · The ridge VAR sleeve

| Report | Summary |
|---|---|
| [Ridge capacity & small barbell](08-ridge-var-sleeve/ridge-capacity-small-barbell.md) | Why ridge vanished inside the 310-pair book, and the protected-pair → ridge → ordinary-pair hierarchy. |
| [Ridge time trend](08-ridge-var-sleeve/ridge-time-trend.md) | 50-day block attribution of the expanding ridge vs rolling and frozen counterfactuals. |
| [Ridge parameter conflicts](08-ridge-var-sleeve/ridge-parameter-conflicts.md) | λ/θ variants standalone vs combined, and how much standalone PnL survives into the book. |
| [Ridge conflict policy](08-ridge-var-sleeve/ridge-conflict-policy.md) | Dual-sign confirmation selected before exposure. Positive in all four development halves. |
| [Ridge rolling reliability](08-ridge-var-sleeve/ridge-rolling-reliability.md) | Causal rolling reliability gates all failed. Production unchanged. |

## 09 · The ALGO instrument

| Report | Summary |
|---|---|
| [ALGO 1,000-day deep dive](09-algo-instrument/algo-1000-day-deepdive.md) | ALGO as market proxy (market corr 0.96–0.997). The book's ALGO exposure. Cross-asset lead tests with BH q-values. |
| [ALGO ridge probe](09-algo-instrument/algo-ridge-probe.md) | ALGO = positive-weight basket (R² 0.984). One-step sign accuracy 52.2%, rank 25 of 51. |
| [Twelve equal ALGO sleeves](09-algo-instrument/algo-twelve-equal-sleeves.md) | Independent \$8.3k ALGO-pair sleeves: small mixed deltas. |
| [ALGO deadlock prediction](09-algo-instrument/algo-deadlock-prediction.md) | Can ALGO predict or resolve vote deadlocks? No (validation AUC 0.48, direction p ≈ 0.4–0.6). |
| [Dedicated ALGO horizon](09-algo-instrument/algo-dedicated-horizon.md) | 210 ridge forecast specs: 6 pass development, 0 profitable on the exposed window. |
| [Joint ALGO allocator](09-algo-instrument/algo-joint-allocator.md) | Constrained mean-variance residual allocation. Only overlay variants are near zero. |
| [ALGO long tilt](09-algo-instrument/algo-long-tilt.md) | A five-fold selection protocol picks no tilt, even though year 4 ALGO returned +27.7%. |
| [ALGO pairs: market-relative?](09-algo-instrument/algo-pair-market-relative.md) | Historical ALGO pair agents were mostly naked asset reversion, not ALGO-relative. |
| [ALGO residual projection](09-algo-instrument/algo-residual-projection.md) | Residual forecasts significant in 3 of 4 folds, but beta projection removes mean as well as variance. |
| [MMBT → ALGO forward OLS](09-algo-instrument/mmbt-algo-forward-ols.md) | A rumoured 30-day lead relationship: HAC t = 0.42, OOS R² ≈ 0. |

Other written material: [`research/DISCORD_PAIR_REVIEW.md`](../research/DISCORD_PAIR_REVIEW.md) (the bot we used to
hand-review ~500 candidate pair diagnostics as a team), the raw pipeline reports in
[`auto_tuning_results/`](../auto_tuning_results/), the notebooks listed in [`notebooks/README.md`](../notebooks/README.md),
and per-folder indexes in [`research/`](../research/README.md), [`experiments/`](../experiments/README.md) and
[`archive/`](../archive/README.md).

## Figure gallery

<table>
<tr>
<td width="33%"><img src="figures/fifty-pairs-aeno-nwig.png" alt="AENO/NWIG four-panel"><br><sub>A structural pair (AENO/NWIG): prices, hedge β, spread z with trades, cumulative PnL.</sub></td>
<td width="33%"><img src="figures/johansen-summary.png" alt="Johansen summary"><br><sub>Bivariate and basket Johansen trace statistics on the Kalman-passing network.</sub></td>
<td width="33%"><img src="figures/cointegration-persistence-50d-blocks.png" alt="Cointegration persistence"><br><sub>No pair is cointegrated in more than 6 of 15 fifty-day blocks.</sub></td>
</tr>
<tr>
<td><img src="figures/top30-oos-pair-diagnostics.png" alt="Top-30 decay"><br><sub>Testbed v2: OOS retention vs median in-sample year, and conflict blocking.</sub></td>
<td><img src="figures/ridge-50day-blocks.png" alt="Ridge blocks"><br><sub>Standalone ridge sleeve by 50-day block.</sub></td>
<td><img src="figures/smah-ilvx-sticky-beta.png" alt="Sticky beta"><br><sub>Sticky through-origin β with burst adaptation (SMAH/ILVX).</sub></td>
</tr>
<tr>
<td><img src="figures/ridge-param-surface.png" alt="Ridge parameter surface"><br><sub>Ridge λ/θ parameter surface from the Optuna study.</sub></td>
<td><img src="figures/algo-1000-day-deepdive.png" alt="ALGO deep dive"><br><sub>ALGO as a market and factor instrument.</sub></td>
</tr>
</table>

## Where each report came from

| Original path | Now |
|---|---|
| `novy-marx-multisignal-brief.md` | [`literature/novy-marx-multisignal-brief.md`](literature/novy-marx-multisignal-brief.md) |
| `model-free-aggregation-brief.md` | [`literature/model-free-aggregation-brief.md`](literature/model-free-aggregation-brief.md) |
| `signal_overlap_brief_assessment.md` | [`literature/signal-overlap-brief-assessment.md`](literature/signal-overlap-brief-assessment.md) |
| `analysis_outputs/generator_forensics/forensics.txt` | [`01-data-and-market-structure/generator-forensics.md`](01-data-and-market-structure/generator-forensics.md) |
| `analysis_outputs/generator_forensics/seed_search.txt` | [`01-data-and-market-structure/rng-seed-recovery-attempt.md`](01-data-and-market-structure/rng-seed-recovery-attempt.md) |
| `TODO_seasonality.md` | [`01-data-and-market-structure/seasonality-and-reversal.md`](01-data-and-market-structure/seasonality-and-reversal.md) |
| `analysis_outputs/pair_correlation_by_year/pair_correlation_by_year.md` | [`01-data-and-market-structure/pair-correlation-by-year.md`](01-data-and-market-structure/pair-correlation-by-year.md) |
| `cusum_output/daniel_pairs/beta_exposure.md` | [`01-data-and-market-structure/market-beta-exposure.md`](01-data-and-market-structure/market-beta-exposure.md) |
| `research/cointegration/cointegration_output/all_pair_spread_scores/README.md` | [`02-pair-discovery/all-pair-spread-scores.md`](02-pair-discovery/all-pair-spread-scores.md) |
| `research/cointegration/cointegration_output/short_regime_analysis/README.md` | [`02-pair-discovery/short-regime-analysis.md`](02-pair-discovery/short-regime-analysis.md) |
| `cusum_output/kalman_pair_discovery/kalman_stationary_pairs.md` | [`02-pair-discovery/kalman-stationary-pairs.md`](02-pair-discovery/kalman-stationary-pairs.md) |
| `cusum_output/kalman_pair_discovery/johansen_report.md` | [`02-pair-discovery/johansen-kalman-network.md`](02-pair-discovery/johansen-kalman-network.md) |
| `cusum_output/kalman_pair_discovery/johansen_all_pairs.md` | [`02-pair-discovery/johansen-all-pairs.md`](02-pair-discovery/johansen-all-pairs.md) |
| `cusum_output/kalman_pair_discovery/johansen_all_pairs_i1.md` | [`02-pair-discovery/johansen-all-pairs-i1.md`](02-pair-discovery/johansen-all-pairs-i1.md) |
| `cusum_output/kalman_pair_discovery/johansen_all_pairs_i1_strict.md` | [`02-pair-discovery/johansen-all-pairs-i1-strict.md`](02-pair-discovery/johansen-all-pairs-i1-strict.md) |
| `analysis_outputs/testbedv2_pair_structure/pair_structure_report.md` | [`02-pair-discovery/pair-structure-audit.md`](02-pair-discovery/pair-structure-audit.md) |
| `analysis_outputs/testbedv2_corr_cusum_screen/corr_cusum_screen_report.md` | [`02-pair-discovery/correlation-cusum-screen.md`](02-pair-discovery/correlation-cusum-screen.md) |
| `analysis_outputs/pair_clusters/report.md` | [`02-pair-discovery/pair-clusters.md`](02-pair-discovery/pair-clusters.md) |
| `analysis_outputs/pair_clusters/cluster_backtest.md` | [`02-pair-discovery/pair-cluster-basket-backtest.md`](02-pair-discovery/pair-cluster-basket-backtest.md) |
| `analysis_outputs/new_tuning_pairs_walkforward/walkforward_report.md` | [`02-pair-discovery/restored-pairs-walkforward.md`](02-pair-discovery/restored-pairs-walkforward.md) |
| `analysis_outputs/new_tuning_pairs_annual_walkforward/annual_walkforward_report.md` | [`02-pair-discovery/restored-pairs-annual-walkforward.md`](02-pair-discovery/restored-pairs-annual-walkforward.md) |
| `analysis_outputs/removed_pair_investigation/report.md` | [`02-pair-discovery/removed-pair-investigation.md`](02-pair-discovery/removed-pair-investigation.md) |
| `cusum_output/daniel_pairs/pair_prune.md` | [`02-pair-discovery/pair-prune-leave-one-out.md`](02-pair-discovery/pair-prune-leave-one-out.md) |
| `cusum_output/daniel_pairs/mdgi_htrk_investigation.md` | [`02-pair-discovery/mdgi-htrk-investigation.md`](02-pair-discovery/mdgi-htrk-investigation.md) |
| `cusum_output/daniel_pairs/nayo_srtx_investigation.md` | [`02-pair-discovery/nayo-srtx-investigation.md`](02-pair-discovery/nayo-srtx-investigation.md) |
| `cusum_output/daniel_pairs/aeno_nwig_proof.md` | [`02-pair-discovery/aeno-nwig-retune-proof.md`](02-pair-discovery/aeno-nwig-retune-proof.md) |
| `cusum_output/pair_seed_explorer/report.md` | [`02-pair-discovery/pair-seed-explorer/rtth-nayo.md`](02-pair-discovery/pair-seed-explorer/rtth-nayo.md) |
| `cusum_output/pair_seed_explorer/ccns_srtx/report.md` | [`02-pair-discovery/pair-seed-explorer/ccns-srtx.md`](02-pair-discovery/pair-seed-explorer/ccns-srtx.md) |
| `cusum_output/pair_seed_explorer/ctgi_eelt/report.md` | [`02-pair-discovery/pair-seed-explorer/ctgi-eelt.md`](02-pair-discovery/pair-seed-explorer/ctgi-eelt.md) |
| `cusum_output/pair_seed_explorer/hett_ulxy/report.md` | [`02-pair-discovery/pair-seed-explorer/hett-ulxy.md`](02-pair-discovery/pair-seed-explorer/hett-ulxy.md) |
| `cusum_output/pair_seed_explorer/hret_ctgi/report.md` | [`02-pair-discovery/pair-seed-explorer/hret-ctgi.md`](02-pair-discovery/pair-seed-explorer/hret-ctgi.md) |
| `cusum_output/pair_seed_explorer/huxz_acac/report.md` | [`02-pair-discovery/pair-seed-explorer/huxz-acac.md`](02-pair-discovery/pair-seed-explorer/huxz-acac.md) |
| `cusum_output/STAGED_TUNING.md` | [`03-kalman-cusum-filter/staged-tuning.md`](03-kalman-cusum-filter/staged-tuning.md) |
| `cusum_output/FILTER_SIMPLIFICATION.md` | [`03-kalman-cusum-filter/filter-simplification.md`](03-kalman-cusum-filter/filter-simplification.md) |
| `cusum_output/SLIM_BOOK.md` | [`03-kalman-cusum-filter/slim-book.md`](03-kalman-cusum-filter/slim-book.md) |
| `cusum_output/DEAD_PAIR_ROWS.md` | [`03-kalman-cusum-filter/dead-pair-rows.md`](03-kalman-cusum-filter/dead-pair-rows.md) |
| `cusum_output/pair_seg_tuning/tuning_report.md` | [`03-kalman-cusum-filter/pairseg-kalman-tuning.md`](03-kalman-cusum-filter/pairseg-kalman-tuning.md) |
| `cusum_output/multi_pair_dashboard/multi_pair_dashboard_report.md` | [`03-kalman-cusum-filter/multi-pair-dashboard.md`](03-kalman-cusum-filter/multi-pair-dashboard.md) |
| `cusum_output/pair_strategy_wf/wf_report.md` | [`03-kalman-cusum-filter/pairseg-walkforward.md`](03-kalman-cusum-filter/pairseg-walkforward.md) |
| `research/cusum_legacy/arl_calibration/arl_calibration_report.md` | [`03-kalman-cusum-filter/cusum-arl-calibration.md`](03-kalman-cusum-filter/cusum-arl-calibration.md) |
| `research/cusum_legacy/injection_test/injection_test_report.md` | [`03-kalman-cusum-filter/cusum-injection-test.md`](03-kalman-cusum-filter/cusum-injection-test.md) |
| `research/cusum_legacy/kalman_validation_output/SMAH_NGTE_validation_report.md` | [`03-kalman-cusum-filter/smah-ngte-kalman-validation.md`](03-kalman-cusum-filter/smah-ngte-kalman-validation.md) |
| `cusum_output/daniel_pairs/ou_scale_fix.md` | [`03-kalman-cusum-filter/ou-signal-scale-fix.md`](03-kalman-cusum-filter/ou-signal-scale-fix.md) |
| `cusum_output/daniel_pairs/adf_gate_necessity.md` | [`03-kalman-cusum-filter/adf-gate-necessity.md`](03-kalman-cusum-filter/adf-gate-necessity.md) |
| `cusum_output/fifty_pairs/report.md` | [`04-books-and-sleeves/fifty-pairs.md`](04-books-and-sleeves/fifty-pairs.md) |
| `cusum_output/fifty_pairs/timing_analysis.md` | [`04-books-and-sleeves/entry-timing-analysis.md`](04-books-and-sleeves/entry-timing-analysis.md) |
| `cusum_output/pair_books/report.md` | [`04-books-and-sleeves/pair-books.md`](04-books-and-sleeves/pair-books.md) |
| `cusum_output/robust_hybrid/report.md` | [`04-books-and-sleeves/robust-hybrid.md`](04-books-and-sleeves/robust-hybrid.md) |
| `cusum_output/robust_hybrid/adaptive_v2_report.md` | [`04-books-and-sleeves/robust-hybrid-adaptive-v2.md`](04-books-and-sleeves/robust-hybrid-adaptive-v2.md) |
| `analysis_outputs/current_execution_audit/report.md` | [`04-books-and-sleeves/execution-audit.md`](04-books-and-sleeves/execution-audit.md) |
| `analysis_outputs/factor_exposure/report.md` | [`04-books-and-sleeves/factor-exposure.md`](04-books-and-sleeves/factor-exposure.md) |
| `analysis_outputs/block_850_950_attribution/report.md` | [`04-books-and-sleeves/weak-block-851-950-attribution.md`](04-books-and-sleeves/weak-block-851-950-attribution.md) |
| `cusum_output/VALIDATION_PROTOCOL.md` | [`05-validation-and-overfitting/validation-protocol.md`](05-validation-and-overfitting/validation-protocol.md) |
| `cusum_output/OVERFIT_REDUCTION.md` | [`05-validation-and-overfitting/overfit-reduction.md`](05-validation-and-overfitting/overfit-reduction.md) |
| `cusum_output/STEP3_PER_PAIR_VERDICT.md` | [`05-validation-and-overfitting/per-pair-tuning-verdict.md`](05-validation-and-overfitting/per-pair-tuning-verdict.md) |
| `cusum_output/SIMPLE_VS_COMPLEX.md` | [`05-validation-and-overfitting/simple-vs-complex.md`](05-validation-and-overfitting/simple-vs-complex.md) |
| `analysis_outputs/synthetic_null/report.md` | [`05-validation-and-overfitting/synthetic-null-testing.md`](05-validation-and-overfitting/synthetic-null-testing.md) |
| `analysis_outputs/top30_oos_decay_report.md` | [`05-validation-and-overfitting/top30-oos-decay.md`](05-validation-and-overfitting/top30-oos-decay.md) |
| `cusum_output/daniel_pairs/tuning_report.md` | [`05-validation-and-overfitting/pareto-pair-tuning.md`](05-validation-and-overfitting/pareto-pair-tuning.md) |
| `cusum_output/daniel_pairs/train_test_balance.md` | [`05-validation-and-overfitting/train-test-balance.md`](05-validation-and-overfitting/train-test-balance.md) |
| `DIAGNOSIS_AND_RECOMMENDATIONS.md` | [`06-ou-engine-and-tuning/ou-engine-diagnosis.md`](06-ou-engine-and-tuning/ou-engine-diagnosis.md) |
| `FRIEND_BOOK_REFERENCE.md` | [`06-ou-engine-and-tuning/baseline-book-reference.md`](06-ou-engine-and-tuning/baseline-book-reference.md) |
| `auto_tuning_results/screen_report.txt` | [`06-ou-engine-and-tuning/pair-screen-train.md`](06-ou-engine-and-tuning/pair-screen-train.md) |
| `auto_tuning_results/screen_oos_report.txt` | [`06-ou-engine-and-tuning/pair-screen-oos.md`](06-ou-engine-and-tuning/pair-screen-oos.md) |
| `auto_tuning_results/verification_report.txt` | [`06-ou-engine-and-tuning/pair-verification.md`](06-ou-engine-and-tuning/pair-verification.md) |
| `auto_tuning_results/_ou_winners_table.txt` | [`06-ou-engine-and-tuning/ou-winners-table.md`](06-ou-engine-and-tuning/ou-winners-table.md) |
| `analysis_outputs/four_sigmas_ou_additions/report.md` | [`06-ou-engine-and-tuning/ou-additions-to-four-sigmas.md`](06-ou-engine-and-tuning/ou-additions-to-four-sigmas.md) |
| `analysis_outputs/four_sigmas_ou_additions/report_margin_grid.md` | [`06-ou-engine-and-tuning/ou-additions-margin-grid.md`](06-ou-engine-and-tuning/ou-additions-margin-grid.md) |
| `analysis_outputs/signal_overlap/OVERLAP_VERDICT.md` | [`07-signal-overlap-and-conflicts/overlap-verdict.md`](07-signal-overlap-and-conflicts/overlap-verdict.md) |
| `analysis_outputs/signal_overlap/GBM_DEEPDIVE.md` | [`07-signal-overlap-and-conflicts/conflict-ml-gbm-deepdive.md`](07-signal-overlap-and-conflicts/conflict-ml-gbm-deepdive.md) |
| `analysis_outputs/vote_deadlock_deepdive/final_report.md` | [`07-signal-overlap-and-conflicts/vote-deadlock-final-report.md`](07-signal-overlap-and-conflicts/vote-deadlock-final-report.md) |
| `analysis_outputs/vote_deadlock_deepdive/mechanism_report.md` | [`07-signal-overlap-and-conflicts/vote-deadlock-mechanism.md`](07-signal-overlap-and-conflicts/vote-deadlock-mechanism.md) |
| `analysis_outputs/vote_deadlock_deepdive/control_report.md` | [`07-signal-overlap-and-conflicts/vote-deadlock-controls.md`](07-signal-overlap-and-conflicts/vote-deadlock-controls.md) |
| `analysis_outputs/current_deadlocks/report.md` | [`07-signal-overlap-and-conflicts/deadlock-accounting.md`](07-signal-overlap-and-conflicts/deadlock-accounting.md) |
| `analysis_outputs/deadlock_opportunity/report.md` | [`07-signal-overlap-and-conflicts/deadlock-opportunity.md`](07-signal-overlap-and-conflicts/deadlock-opportunity.md) |
| `analysis_outputs/deadlock_ridge_barbell/report.md` | [`07-signal-overlap-and-conflicts/deadlock-ridge-barbell.md`](07-signal-overlap-and-conflicts/deadlock-ridge-barbell.md) |
| `analysis_outputs/whole_vector_ev/README.md` | [`07-signal-overlap-and-conflicts/whole-vector-ev.md`](07-signal-overlap-and-conflicts/whole-vector-ev.md) |
| `analysis_outputs/moneyness_combiner/README.md` | [`07-signal-overlap-and-conflicts/moneyness-combiner.md`](07-signal-overlap-and-conflicts/moneyness-combiner.md) |
| `analysis_outputs/daily_moneyness_combiner/README.md` | [`07-signal-overlap-and-conflicts/daily-moneyness-combiner.md`](07-signal-overlap-and-conflicts/daily-moneyness-combiner.md) |
| `analysis_outputs/asset_moneyness/README.md` | [`07-signal-overlap-and-conflicts/asset-moneyness.md`](07-signal-overlap-and-conflicts/asset-moneyness.md) |
| `analysis_outputs/adaptive_ev_pair_filter/README.md` | [`07-signal-overlap-and-conflicts/adaptive-ev-pair-filter.md`](07-signal-overlap-and-conflicts/adaptive-ev-pair-filter.md) |
| `analysis_outputs/current_overlap_blackbox/report.md` | [`07-signal-overlap-and-conflicts/overlap-blackbox-ml.md`](07-signal-overlap-and-conflicts/overlap-blackbox-ml.md) |
| `analysis_outputs/winning_pair_hedge/development_report.md` | [`07-signal-overlap-and-conflicts/winning-pair-hedge-development.md`](07-signal-overlap-and-conflicts/winning-pair-hedge-development.md) |
| `analysis_outputs/winning_pair_hedge/heldout_report.md` | [`07-signal-overlap-and-conflicts/winning-pair-hedge-heldout.md`](07-signal-overlap-and-conflicts/winning-pair-hedge-heldout.md) |
| `analysis_outputs/pair_hedge_execution/report.md` | [`07-signal-overlap-and-conflicts/pair-hedge-execution.md`](07-signal-overlap-and-conflicts/pair-hedge-execution.md) |
| `analysis_outputs/ridge_smallbarbell_report.md` | [`08-ridge-var-sleeve/ridge-capacity-small-barbell.md`](08-ridge-var-sleeve/ridge-capacity-small-barbell.md) |
| `analysis_outputs/ridge_time_trend/report.md` | [`08-ridge-var-sleeve/ridge-time-trend.md`](08-ridge-var-sleeve/ridge-time-trend.md) |
| `analysis_outputs/ridge_parameter_conflicts/report.md` | [`08-ridge-var-sleeve/ridge-parameter-conflicts.md`](08-ridge-var-sleeve/ridge-parameter-conflicts.md) |
| `analysis_outputs/ridge_conflict_policy/report.md` | [`08-ridge-var-sleeve/ridge-conflict-policy.md`](08-ridge-var-sleeve/ridge-conflict-policy.md) |
| `analysis_outputs/ridge_rolling_reliability/report.md` | [`08-ridge-var-sleeve/ridge-rolling-reliability.md`](08-ridge-var-sleeve/ridge-rolling-reliability.md) |
| `analysis_outputs/algo_1000_deepdive/report.md` | [`09-algo-instrument/algo-1000-day-deepdive.md`](09-algo-instrument/algo-1000-day-deepdive.md) |
| `analysis_outputs/algo_ridge_probe/probe.txt` | [`09-algo-instrument/algo-ridge-probe.md`](09-algo-instrument/algo-ridge-probe.md) |
| `analysis_outputs/algo12_equal_sleeves/equal_sleeve_report.md` | [`09-algo-instrument/algo-twelve-equal-sleeves.md`](09-algo-instrument/algo-twelve-equal-sleeves.md) |
| `analysis_outputs/algo_deadlock_prediction/report.md` | [`09-algo-instrument/algo-deadlock-prediction.md`](09-algo-instrument/algo-deadlock-prediction.md) |
| `analysis_outputs/algo_dedicated_horizon/report.md` | [`09-algo-instrument/algo-dedicated-horizon.md`](09-algo-instrument/algo-dedicated-horizon.md) |
| `analysis_outputs/algo_joint_allocator/report.md` | [`09-algo-instrument/algo-joint-allocator.md`](09-algo-instrument/algo-joint-allocator.md) |
| `analysis_outputs/algo_long_tilt/algo_long_tilt_report.md` | [`09-algo-instrument/algo-long-tilt.md`](09-algo-instrument/algo-long-tilt.md) |
| `analysis_outputs/algo_pair_market_relative/algo_pair_interpretation.md` | [`09-algo-instrument/algo-pair-market-relative.md`](09-algo-instrument/algo-pair-market-relative.md) |
| `analysis_outputs/algo_residual_projection/report.md` | [`09-algo-instrument/algo-residual-projection.md`](09-algo-instrument/algo-residual-projection.md) |
| `analysis_outputs/mmbt_algo_forward_ols/report.md` | [`09-algo-instrument/mmbt-algo-forward-ols.md`](09-algo-instrument/mmbt-algo-forward-ols.md) |
