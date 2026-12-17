# What we learned: fourteen findings

Each finding links to the reports with the full evidence.

**1. The panel is ~3 factors plus a handful of real pairs.**
Returns are close to Gaussian (Jarque–Bera rejects for 1/51 assets) with little ARCH. Only **3 eigenvalues** clear the
Marchenko–Pastur edge, and the top one explains 23% of variance. Only **7 of 1,225 pairs** hold residual ADF < −3 in
both halves of the sample. Six of them are protected pairs in the book, and the seventh protected pair, EORC/NGTE, is
the fifth-strongest Johansen relationship. A 23.6-million-hypothesis attempt to recover the
generator's RNG seed found nothing beyond its own noise ceiling, and 2 dp price rounding makes state recovery impossible
in principle.
→ [generator forensics](01-data-and-market-structure/generator-forensics.md) ·
[seed search](01-data-and-market-structure/rng-seed-recovery-attempt.md) ·
[MDGI/HTRK "are they built in pairs?"](02-pair-discovery/mdgi-htrk-investigation.md) ·
[Johansen screens](02-pair-discovery/johansen-kalman-network.md)

**2. Score-based selection does not survive. Structural selection does.**
The pairs book scored **878** on the 501–750 window we had been selecting on and **599** on the organiser's hidden feed,
a 32% haircut. Under a strict train-only protocol, per-pair tuning bought **+14.0** on train blocks and lost **−15.5**
held-out. A winner's-curse experiment showed the top selection decile loses **70%** of its edge out of sample. On the
fresh days 1001–1500 the structural core lost 4% while the score-selected pairs lost 69%.
→ [false-discovery post-mortem](05-validation-and-overfitting/false-discovery-postmortem.md) ·
[overfit reduction](05-validation-and-overfitting/overfit-reduction.md) ·
[per-pair tuning verdict](05-validation-and-overfitting/per-pair-tuning-verdict.md) ·
[seasonality & winner's curse](01-data-and-market-structure/seasonality-and-reversal.md) ·
[top-30 OOS decay](05-validation-and-overfitting/top30-oos-decay.md)

**3. A pre-registered validation protocol.**
After the 599 print we wrote the rules down before running the next experiment. Days 501–750 are "burned" and not a
holdout. A change must improve **both** train blocks independently, not just their average. A grid spike whose
neighbours fail is rejected. Per-pair effects must be portfolio-confirmed. Robustness is judged by the **block floor**,
not the median. Structural criteria outrank score criteria.
→ [validation protocol](05-validation-and-overfitting/validation-protocol.md)

**4. The pairs-book edge is real, short-horizon mean reversion.**
Replayed on 450 endpoint-free null paths (common-index bootstrap, per-asset bootstrap, matched correlated Gaussians),
the real-data score of 986 was never reached (best null 217, empirical p ≈ 0.002). Block bootstraps put two-thirds of
the edge inside 5-day horizons and 95% inside 20 days. Injecting synthetic cointegration gives a score that rises
monotonically with the true reversion speed. Phase surrogates, which keep every linear auto- and cross-covariance, score
a median of **748**, so about **24%** of the realised 986 was this particular path. We also caught a subtle bug in our own
first null: permutations pin the terminal price, which creates a Brownian bridge with real, exploitable mean reversion.
→ [synthetic null testing](05-validation-and-overfitting/synthetic-null-testing.md)

<p align="center"><img src="figures/synthetic-null-testing.png" width="85%" alt="Synthetic null testing"></p>

**5. Under this score, bang-bang is (almost) optimal and conviction is not monetisable.**
Scaling a conviction-weighted book by k and clipping to caps peaks near **k ≈ 8**, where 94% of positions are pinned at
the limit and the book is 0.989 correlated with pure sign × cap. Conviction does carry information: real minus shuffled
magnitudes is +180 at low leverage. But the objective pushes you to a leverage where it is destroyed. A flat,
equal-magnitude book exactly matches the best conviction book (845.3). The decline past the peak is volatility, not
turnover.
→ [model-free aggregation brief, Part 3b](literature/model-free-aggregation-brief.md) ·
[overlap verdict](07-signal-overlap-and-conflicts/overlap-verdict.md)

**6. Conflict resolution: one pair, one vote. Every learned arbitrator failed.**
The 88 pairs are about **67 independent bets** (Meucci effective breadth), not the 12 an external brief claimed, so IR
inflation is about 1.15×, not 2.7×. The real defect was that κ·|z| priority voting made the heaviest pair the dictator
on **98.4%** of contested asset-days. Equal votes fixed it. Exact ties should go flat: breaking them with magnitude cost
−25 / −11. A gradient-boosted conflict arbitrator memorised train (1488 vs 790) and lost out of sample (801 vs 915).
Across 81 configurations the best test AUC was 0.5255, while the book needs 54–56% accuracy just to break even. EV
models, moneyness combiners, adaptive EV filters, ALGO-based tie-breaking and complete-hedge execution all lost on held-out
data.
→ [signal-overlap assessment](literature/signal-overlap-brief-assessment.md) ·
[GBM deep dive](07-signal-overlap-and-conflicts/conflict-ml-gbm-deepdive.md) ·
[vote deadlocks](07-signal-overlap-and-conflicts/vote-deadlock-final-report.md) ·
[whole-vector EV](07-signal-overlap-and-conflicts/whole-vector-ev.md)

**7. The Kalman filter's "bug" was doing real work.**
The pair filter hard-codes observation noise R = 1 against a measured residual variance of ~1.4e-3, which suppresses the
gain ~700×. Fixing it makes β a better *estimator* (tracking error 0.0036 vs 0.0042, NIS ≈ 1) but a worse *strategy*
(train median 872 → 829–840) because a fast β absorbs the very spread you want to trade. With q correctly scaled, CUSUM
cuts fall from 17 to 1: the whole break/snap/inflate chain existed to compensate for a mis-scaled q. Being through-origin,
the filter's β also converges to the log-price ratio, which is why q looked inert across eight orders of magnitude.
→ [staged tuning](03-kalman-cusum-filter/staged-tuning.md) ·
[filter simplification](03-kalman-cusum-filter/filter-simplification.md) ·
[NAYO/SRTX](02-pair-discovery/nayo-srtx-investigation.md)

**8. A units bug silently disabled 13 of 21 pairs.**
The OU rewrite produced a signal equal to −z·(1−e^−κ), which is 10–40× smaller than the z-scores the thresholds were
written for, so 13 pairs could never trade. Recalibrating thresholds to percentiles of each pair's own train-window
signal took the book from **155.6 → 511.0** on train and **262.6 → 521.7** on test.
→ [OU signal-scale fix](03-kalman-cusum-filter/ou-signal-scale-fix.md)

**9. Small-z entries are the engine. Flip-at-extremes and seasonality are not.**
713 episodes entered at |z| ∈ [0.27, 0.75) win **92%** of the time. Waiting for big divergences halves the sleeve in both
windows. Spreads overshoot the opposite extreme only 42% of the time, so flip-at-extremes loses to flip-at-mean at every
threshold. There is no 250-day seasonality (periodogram below the AR(1) null, permutation ANOVA p = 0.21–0.88). The
leaderboard fall came from edge decay plus regime drift: volatility and correlation rose and cointegration prevalence fell
year on year.
→ [entry timing](04-books-and-sleeves/entry-timing-analysis.md) ·
[seasonality & reversal](01-data-and-market-structure/seasonality-and-reversal.md)

**10. The OU engine's per-pair wins were partly an OOS-selection artefact. We retracted our own headline.**
On 76 catalog pairs the tuned OU engine beat z-bands on 31 (+\$74k desired OOS PnL) and lost on 45 (−\$137k). A hybrid
pruned by leave-one-out to score **1057** on the OOS window (vs the baseline's 974) was **rejected**, because its
in-sample score (831) was far below the baseline's (927). On the primary in-sample metric, aggregate z-band PnL beat OU
by about \$150k, so the "31 winners" story was driven by selecting on OOS. The criterion became in-sample first, with OOS
for verification only. Separately, the stable-8 OU book beat every placebo pair (placebo max OOS Sharpe 1.42), and an
ML conflict layer that beat the baseline in-sample (950 vs 927) collapsed on validation.
→ [OU engine diagnosis](06-ou-engine-and-tuning/ou-engine-diagnosis.md) ·
[pair verification](06-ou-engine-and-tuning/pair-verification.md)

**11. Diversification beats simplicity, and per-pair parameters do not earn.**
A 161-line "structural only" book (6 disjoint cointegrated pairs + ridge) scores 479 vs 853 for the 1,091-line book. The
gap is the extra *sleeves and pairs*, not the tuning. Replacing ~210 per-pair numbers with one shared config costs 2
points of block floor. Per-pair EV/priority was the one per-pair quantity that mattered, because it decided conflicts.
Dead rows that looked inert were silently re-weighting the conflict resolver through a hub penalty.
→ [simple vs complex](05-validation-and-overfitting/simple-vs-complex.md) ·
[slim book](03-kalman-cusum-filter/slim-book.md) ·
[dead pair rows](03-kalman-cusum-filter/dead-pair-rows.md)

**12. ALGO is the market, and the market is not forecastable here.**
ALGO is a positive-weight basket of the other 50 (contemporaneous R² 0.984, 0.961 out of sample), and its one-step
ridge forecast is no better than the average asset's (sign accuracy 52.2%). Long tilts, dedicated-horizon models, joint
allocators, deadlock prediction and a 30-day MMBT→ALGO regression were each rejected under development-only selection.
The residual basket that did pass validation earned nothing on fresh data.
→ [ALGO 1,000-day deep dive](09-algo-instrument/algo-1000-day-deepdive.md) ·
[ALGO ridge probe](09-algo-instrument/algo-ridge-probe.md) · [all ALGO studies](README.md#09--the-algo-instrument)

**13. The ridge sleeve is the complementary signal, and capacity ordering matters.**
On its own the ridge VAR scored 226/321 (train/test) and made the book test-heavy while the pairs were train-heavy.
Inside a 310-pair book it reached only 2 assets because capacity was allocated to pairs first. A protected-pair →
ridge → ordinary-pair hierarchy recovered it. Ridge confidence is a normalised magnitude, not a probability. A rolling
reliability gate and parameter re-tunes did not pass development.
→ [ridge capacity](08-ridge-var-sleeve/ridge-capacity-small-barbell.md) ·
[ridge time trend](08-ridge-var-sleeve/ridge-time-trend.md) ·
[ridge conflict policy](08-ridge-var-sleeve/ridge-conflict-policy.md)

**14. On truly unseen data, fewer fitted choices meant less decay.**
From days 751–1000 to days 1001–1500 the OU hybrid fell **−47%**, the pairs book **−42%** and the 8-pair OU book
**−9%**, with the best Sharpe of all. A clean CPCV of the frozen pairs book (path-score mean 1003, every path positive)
could not see this coming, because CPCV of a frozen book cannot undo selection that already happened on the same days.
→ [`experiments/_investigate_new_oos_decay.py`](../experiments/_investigate_new_oos_decay.py) ·
[`auto_tuning_results/_new_oos_decay.json`](../auto_tuning_results/_new_oos_decay.json)
