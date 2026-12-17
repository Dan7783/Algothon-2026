# How the strategies and tuners work

### 1. The pairs book: `four_sigmas.py`

```mermaid
flowchart LR
    P[prices.txt<br/>51 × t] --> PA["88 PairAgents<br/>sticky Kalman β + CUSUM<br/>OU-normalised z-bands<br/>ADF / κ gates"]
    P --> RV["Ridge VAR sleeve<br/>λ=1.52, θ=0.31<br/>confirm λ=2.0, θ=1.35<br/>gate: ≥35 lag links"]
    P --> AR["ALGO residual basket<br/>11 ALGO–asset pairs<br/>$100k / 11 slots<br/>β-neutral projection"]
    PA -->|"±1 vote per leg<br/>(protected 7 × 4)"| V{"asset-level<br/>consensus"}
    RV -->|"weight 0.75<br/>dual-sign confirm"| V
    V -->|"winner → full $10k<br/>exact tie → flat"| B[bang-bang book]
    RV -.->|"deadlock overlay<br/>fills tied assets"| B
    AR --> B
```

* **Pair agents.** Each pair runs a sticky, through-origin Kalman hedge ratio on log prices with CUSUM change
  detection, burst adaptation and covariance inflation (`PairSegFilter`). The spread is normalised on a rolling OU fit
  and traded with per-pair z-band profiles (entries between 0.8σ and 2.4σ, median 1.3σ, exits at the mean), gated by
  ADF and OU-κ checks. Seven **protected** pairs (AENO/NWIG, CTGI/EELT, EORC/NGTE, HETT/ULXY, HUXZ/ACAC, RTTH/NAYO,
  SMAH/ILVX) were chosen for persistent cointegration across sub-windows, and they get a 4× vote.
* **Consensus, not allocation.** Instead of each pair claiming capital, every active pair casts a direction vote on both
  of its legs. The book sums votes per instrument and takes the full limit in the winning direction. Equal votes beat
  κ·|z| "priority" votes by +44.6 / +65.3 on the two windows, because priority weights varied 600× across pairs and one
  pair decided 98.4% of contested assets (finding 6).
* **Ridge VAR sleeve.** A regularised 50×50 lagged cross-asset return forecast with an independent confirmation model.
  It votes with weight 0.75, and fills assets whose pair vote ties exactly (the deadlock overlay).
* **ALGO residual basket.** ALGO is a near-exact positive-weight basket of the other 50 (R² = 0.98). Eleven ALGO-vs-asset
  pairs trade the residual using ALGO's cheap \$100k capacity. This sleeve died on fresh data (\$96 → \$2/day).

### 2. The OU optimal-stopping engine: `testbedv3.py` → `latest_strategy.py`

```mermaid
flowchart LR
    Y[y, x log prices] --> K["PairSegFilter<br/>Kalman β_t, CUSUM cuts,<br/>covariance inflation"]
    K --> S["spread s_t = y − β_t x"]
    S --> OU["rolling OU MLE<br/>κ, θ, σ (EWMA-smoothed)"]
    OU --> A["a* = optimal entry<br/>Zeng & Lee (2014)<br/>brentq root of F(a)"]
    A --> SM["state machine<br/>enter when abs z ≥ a*<br/>flip at the opposite a* (optimal)<br/>or exit at the mean"]
    SM --> D["$10k / leg"]
```

The entry threshold is not tuned. It is solved from the fitted OU parameters and the round-trip cost using the
Zeng & Lee (2014) optimal-threshold equation (a truncated series, root-found with Brent's method). Exit is either the
paper's "hold until the opposite threshold" rule or a conventional mean exit (`MERGED_OU_EXIT`). The mean exit cut OU
flips by 26% and helped conflict management. `latest_strategy.py` runs only the **stable-8** pairs on this engine. It
deploys little capital (score 314 on fresh data), but it had the **highest Sharpe (6.10) and the smallest decay (−9%)**
of any book on days 1001–1500.

<p align="center"><img src="figures/ou-engine-rtth-nayo.png" width="70%" alt="OU engine on RTTH/NAYO"><br>
<sub>OU engine on RTTH/NAYO: spread z with flips at ±a*, rolling κ/σ, and cumulative PnL (official-engine score 61.9).</sub></p>

### 3. Hybrids: `merged_strategy.py`, `merged_ou.py`

These are the pairs book with the OU engine swapped in on the pairs where it won head-to-head, and they come with seven
conflict-resolution modes (`shared`, `sleeve`, `ou_flat`, `twopass`, `flat_conflict`, `stronger_vote`, `ml`). The full
story, including a retracted "beats the baseline" result, is in
[`docs/06-ou-engine-and-tuning/ou-engine-diagnosis.md`](06-ou-engine-and-tuning/ou-engine-diagnosis.md) and finding 10.


## Tuning and validation

| Component | What it does |
|---|---|
| [`cointegration_screen.py`](../screening/cointegration_screen.py) | One ADF test per pair on the full history with Benjamini–Hochberg correction. Written for the [post-mortem](05-validation-and-overfitting/false-discovery-postmortem.md). |
| [`latest_tuner.py`](../tuning/latest_tuner.py) | Per-pair **Sobol-initialised BIPOP (restart) CMA-ES** via Optuna/OptunaHub. **Purged walk-forward** objective on days 30–800, strict OOS report on 801–1000. All studies persisted to SQLite for the Optuna dashboard. |
| [`windowed_tuner.py`](../tuning/windowed_tuner.py) | **Combinatorial purged CV** objective (N groups, k test groups, purge + embargo): maximise mean − λ·std of path scores. Sobol candidates are evaluated in `jax.vmap` batches. |
| [`jax_pair_kernel.py`](../tuning/jax_pair_kernel.py) | Static-shape functional rewrite of the single-pair backtest (`lax.scan`, masked OU buffers, fixed-iteration a* solver). **18× faster** per score than the official NumPy engine. Batched CPCV runs at 9.3 ms/trial, **157×** faster than the legacy windowed trial. Rank correlation with the official engine: 0.92 Pearson / 0.86 Spearman ([benchmark](../auto_tuning_results/jax_cpcv_benchmark.json)). |
| [`cluster_medoid.py`](../tuning/cluster_medoid.py) | HDBSCAN over the normalised trial history, returning the **medoid of the best cluster**: a typical good parameter set instead of a lucky best trial. |
| [`pair_screener.py`](../screening/pair_screener.py) | Screens all 1,225 tradable pairs without an HMM: **PELT changepoints** on spread level and volatility, rolling-window cointegration, half-life bounds, Kalman-β stability, vol-regime PnL. |
| [`verify_pairs.py`](../screening/verify_pairs.py) | Are the survivors real or noise from 1,225 combinations? Binomial null of expected false passers, **Benjamini–Hochberg FDR**, OOS re-screen, a **placebo cohort tuned with an identical budget**, and the **Deflated Sharpe Ratio** per finalist. |
| [`experiments/_run_cpcv.py`](../experiments/_run_cpcv.py) | CPCV path-score distribution for any frozen book. |
| [`overfit/critical_values.py`](../overfit/critical_values.py) | Novy-Marx (2015) best-k-of-n critical values, including the correlated-signal generalisation. |
| [`research/synthetic_null.py`](../research/synthetic_null.py) | 1,594 synthetic 1000-day price paths (bootstraps, matched Gaussians, phase surrogates, injected cointegration) replayed through the real book. |
| [`research/block_consistency.py`](../research/block_consistency.py), [`research/pair_audit_trainonly.py`](../research/pair_audit_trainonly.py) | Protocol tooling: per-block scores and floors, and leave-one-out marginals judged on train blocks only. |

<table>
<tr>
<td width="50%"><img src="figures/pair-verification.png" alt="Pair verification"><br><sub>Verification: OOS Sharpe for current (blue), newly screened (green) and placebo (red) pairs, and screen score vs Sharpe retention.</sub></td>
<td width="50%"><img src="figures/screen-oos-window-heatmap.png" alt="Screen OOS heatmap"><br><sub>Universe screen re-run on the strict OOS window. Real relationships keep passing, noise dies.</sub></td>
</tr>
</table>

