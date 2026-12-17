# Papers and references

Papers we restated, implemented or tested against. Sections in brackets show where each is used.

**Overfitting, selection and validation**
* Novy-Marx, R. (2015). *Backtesting Strategies Based on Multiple Signals.* NBER Working Paper 21329. [nber.org/papers/w21329](https://www.nber.org/papers/w21329) [brief, `overfit/`]
* Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality.* Journal of Portfolio Management 40(5). [SSRN 2460551](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) [`verify_pairs.py`]
* Bailey, D. H., Borwein, J., López de Prado, M. & Zhu, Q. (2014). *Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance.* Notices of the AMS 61(5). [GBM deep dive]
* López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. Ch. 3 (meta-labelling), Ch. 7 (purged CV and embargo), Ch. 12 (combinatorial purged CV). [tuners, `_run_cpcv.py`]
* Harvey, C. R., Liu, Y. & Zhu, H. (2016). *…and the Cross-Section of Expected Returns.* Review of Financial Studies 29(1). [doi:10.1093/rfs/hhv059](https://doi.org/10.1093/rfs/hhv059)
* Benjamini, Y. & Hochberg, Y. (1995). *Controlling the False Discovery Rate.* JRSS B 57(1). [`verify_pairs.py`]
* McLean, R. D. & Pontiff, J. (2016). *Does Academic Research Destroy Stock Return Predictability?* Journal of Finance 71(1).

**Pairs trading, cointegration and mean reversion**
* Zeng, Z. & Lee, C.-G. (2014). *Pairs trading: optimal thresholds and profitability.* Quantitative Finance 14(11), 1881–1893. [doi:10.1080/14697688.2014.917806](https://doi.org/10.1080/14697688.2014.917806) [OU engine a*]
* Engle, R. F. & Granger, C. W. J. (1987). *Co-integration and Error Correction.* Econometrica 55(2).
* Johansen, S. (1991). *Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian VAR Models.* Econometrica 59(6). [Johansen screens]
* Gregory, A. W. & Hansen, B. E. (1996). *Residual-based tests for cointegration in models with regime shifts.* Journal of Econometrics 70(1). [`research/cointegration/gregory_hansen_lc.py`]
* Hansen, B. E. (1992). *Tests for Parameter Instability in Regressions with I(1) Processes.* JBES 10(3). [Lc stability test]
* Avellaneda, M. & Lee, J.-H. (2010). *Statistical arbitrage in the US equities market.* Quantitative Finance 10(7).
* d'Aspremont, A. (2011). *Identifying small mean-reverting portfolios.* Quantitative Finance 11(3); Cuturi, M. & d'Aspremont, A. (2013). *Mean Reversion with a Variance Threshold.* ICML.

**Filtering and change detection**
* Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems.* J. Basic Engineering 82(1).
* Page, E. S. (1954). *Continuous Inspection Schemes.* Biometrika 41 (CUSUM).
* Killick, R., Fearnhead, P. & Eckley, I. A. (2012). *Optimal Detection of Changepoints with a Linear Computational Cost.* JASA 107 (PELT). [`pair_screener.py`]
* z411392, *Kalman + CUSUM Segmentation* (TradingView open-source indicator). Inspiration for the sticky Kalman + CUSUM pair filter. A Pine port of our pair version is in `research/pairs_analysis/kalman_cusum_beta_pair.pine`.

**Portfolio construction, breadth and random matrices**
* Grinold, R. & Kahn, R. (2000). *Active Portfolio Management*, ch. 6; Clarke, R., de Silva, H. & Thorley, S. (2002). *Portfolio Constraints and the Fundamental Law of Active Management.* FAJ 58(5).
* Meucci, A. (2009). *Managing Diversification.* Risk 22(5). [effective breadth]
* Marčenko, V. A. & Pastur, L. A. (1967). *Distribution of eigenvalues for some sets of random matrices.* Laloux, L., Cizeau, P., Bouchaud, J.-P. & Potters, M. (1999). *Noise Dressing of Financial Correlation Matrices.* PRL 83; Plerou, V. et al. (2002). PRE 65; Ledoit, O. & Wolf, M. (2004). JMVA 88.
* Ladha, K. (1992). *The Condorcet Jury Theorem, Free Speech, and Correlated Votes.* AJPS 36(3); Berg, S. (1993). *Condorcet's jury theorem, dependency among jurors.* Social Choice and Welfare 10.
* palmbook (2025). *Model-Free Trading Signals Aggregation.* InsiderFinance Wire, 31 March 2025. [aggregation brief, `aggregation/`]
* Thorp, E. O. on continuous Kelly sizing (f* = μ/σ²). [`aggregation/methods.py`]

**Forecast combination and ML in finance** (GBM deep dive)
* Bates, J. M. & Granger, C. W. J. (1969). *The Combination of Forecasts.* Operational Research Quarterly 20(4).
* Stock, J. & Watson, M. (2004). *Combination forecasts of output growth in a seven-country data set.* Journal of Forecasting 23(6).
* Timmermann, A. (2006). *Forecast Combinations.* Handbook of Economic Forecasting, vol. 1.
* Smith, J. & Wallis, K. (2009). *A Simple Explanation of the Forecast Combination Puzzle.* OBES 71(3); Claeskens, G., Magnus, J., Vasnev, A. & Wang, W. (2016). IJF 32(3).
* Rossi, B. (2013). *Advances in Forecasting under Instability.* Handbook of Economic Forecasting, vol. 2B.
* Krogh, A. & Vedelsby, J. (1995). *Neural Network Ensembles, Cross Validation, and Active Learning.* NIPS.
* Gu, S., Kelly, B. & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning.* RFS 33(5); Israel, R., Kelly, B. & Moskowitz, T. (2020). *Can Machines "Learn" Finance?* JOIM 18(2).

**Optimisation and clustering**
* Hansen, N. & Ostermeier, A. (2001). *Completely Derandomized Self-Adaptation in Evolution Strategies.* Evolutionary Computation 9(2); Hansen, N. (2009). *Benchmarking a BI-Population CMA-ES on the BBOB-2009 Function Testbed.* GECCO.
* Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
* Campello, R., Moulavi, D. & Sander, J. (2013). *Density-Based Clustering Based on Hierarchical Density Estimates.* PAKDD (HDBSCAN).
* Theiler, J. et al. (1992). *Testing for nonlinearity in time series: the method of surrogate data.* Physica D 58; Prichard, D. & Theiler, J. (1994). PRL 73 (multivariate phase surrogates). [synthetic null]

