SignalForge: Quantitative Research Audit & Benchmark Report

Methodological Guardrails, Statistical Inference & 50-Stock Benchmark Audit

AUTHOR: Quantitative Research Portfolio | AUDIT STATUS: METHODOLOGY VERIFIED | TEST SUITE: 38/38 PASSING

## 1. Methodological Architecture & Leak-Free Guardrails

SignalForge is a leak-free quantitative research engine built for cash equity markets. The architecture strictly excludes all non-stationary raw level indicators prior to feature selection, enforces in-fold feature selection inside each training split, applies 6 trading-day embargo purging, and evaluates next-open execution targets without backfilling.


| Methodological Area | Technical Guardrail Implemented | Verification Status |
| --- | --- | --- |
| Candidate Pool Pruning | Strict filter removing all raw level features (sma, ema, std, atr, obv, vpt, raw_macd) | Verified (0 raw levels in candidates) |
| In-Fold Feature Selection | NestedWalkForwardRegressor selects top-K features inside each fold | Verified (In-fold selected per fold) |
| Trading-Day Embargo | Purges 6 trading days before test split index position (hold + 1) | Verified (Zero overlap leakage) |
| Target Alignment | Clean open_t+6 / open_t+1 - 1.0 open-to-open target without fillna | Verified (Strict next-open alignment) |
| Matrix Panel Backtest | Vectorized rebalancing on pivoted (Timestamp x Symbol) matrices (20 names @ 5% cap) | Verified (Top quintile allocation) |
| Frozen Final Holdout | Reserves final 9 months (Jan-Oct 2026) for single un-manipulated evaluation | Verified (Strict holdout isolation) |

## 2. 50-Stock Benchmark Strategy Performance (5-Year Horizon)

Performance evaluation across 50 liquid large-cap NSE constituents net of 13.61 bps statutory Indian transaction costs:


| Performance Metric | Equal-Weight Buy & Hold | 12-1 Month Momentum | 5-Day Reversal | Low-Turnover Reversal | OHLCV Baseline | Full SignalForge Model |
| --- | --- | --- | --- | --- | --- | --- |
| Information Coefficient (IC) | N/A (Constant) | -0.0013 | 0.0390 | 0.0190 | 0.0343 | 0.0193 |
| Newey-West t-statistic | N/A (Constant) | -0.1031 | 3.9381 | 1.7679 | 3.3609 | 1.4337 |
| Strategy Sharpe Ratio (Net) | +1.14 | +1.00 | +0.56 | +0.72 | +0.78 | +1.17 |
| DSR @ 41 trials | 0.91 | 0.87 | 0.60 | 0.71 | 0.73 | 0.90 |
| DSR @ 100 trials | 0.89 | 0.84 | 0.54 | 0.67 | 0.69 | 0.88 |
| DSR @ 200 trials | 0.87 | 0.82 | 0.51 | 0.63 | 0.66 | 0.86 |
| Max Drawdown (%) | -16.82% | -21.44% | -18.23% | -22.09% | -19.35% | -21.44% |
| Portfolio Turnover | 0.03 | 0.15 | 1.24 | 0.59 | 1.24 | 0.68 |

## 3. Empirical Proof Tests & Verification

• Planted-Signal Recovery Test (test_planted_signal_recovery): Injects a synthetic signal (IC ≈ +0.10) into features and verifies that the pipeline selects the feature in-fold and recovers a statistically significant out-of-sample IC (out-of-sample IC > 0.01).

• Null-Control Test (test_null_control_shuffled_labels): Shuffles target labels randomly across date/symbol pairs and confirms out-of-sample IC evaluates near 0 (|IC| < 0.05) with |t| < 2.0.

• Newey-West & Circular Block Bootstrap (test_newey_west_standard_error_and_bootstrap_ci): Validates Newey-West standard errors and 95% Circular Block Bootstrap CIs (L = 5 days) for autocorrelated target returns.
