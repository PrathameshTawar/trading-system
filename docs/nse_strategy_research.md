# Milestone 6: NSE Cross-Sectional Strategy Research Foundation

> [!WARNING]
> **Data-Readiness Gate: `SURVIVORSHIP_BIASED_EXPLORATORY` (Level C)**  
> This experiment uses a fixed 50-symbol NSE large-cap universe (`data/eod.csv`, `2021-10-04` to `2026-10-01`, 61,999 rows) with no point-in-time historical constituent membership. Do **not** treat these results as unbiased or investable historical performance.

## 1. Strategy Specification (12–1 Month Cross-Sectional Momentum)
- **Signal**: $M_{i,t} = \frac{P_{i,t-21}}{P_{i,t-252}} - 1$ using corporate-action-adjusted prices (`adj_close`), 252-session lookback, 21-session skip, and zero future-value filling.
- **Rebalancing**: Monthly on the last available trading session of each calendar month.
- **Portfolios**:
  - **Long-Only (Practical Cash-Equity Benchmark)**: Equal-weight top 20% (100% gross).
  - **Long-Short (Diagnostic Only)**: Long top 20% / Short bottom 20% (net 0%, gross 200%; not assumed executable in NSE cash equities).
- **Execution & Costs**: Signal at rebalance close $t_k$, executed at next session open $t_k + 1$, net of statutory Indian transaction costs (`13.61` bps one-way) with drift-adjusted turnover.
- **Baseline Fix**: Removed the silent `momentum_12_1 -> return_60d -> return_5d` fallback in `signalforge/modeling/walk_forward.py`.

## 2. Empirical Results (`data/eod.csv`, Level C)

| Strategy | Rank IC (NW $t$-stat) | Gross Return | Net Return (13.61 bps) | Annualized Net Sharpe | Max Drawdown | Monthly Turnover |
| --- | --- | --- | --- | --- | --- | --- |
| **12–1 Momentum (Long-Only Top 20%)** | `-0.0154` (`-0.55`) | `+50.12%` | `+45.30%` | `+0.64` | `-22.54%` | `0.51` |
| **12–1 Momentum (Long-Short Diagnostic)** | `-0.0154` (`-0.55`) | `-11.91%` | `-20.14%` | `-0.34` | `-27.32%` | `1.52` |

### Year-by-Year Net Returns
| Year | Long-Only Top 20% | Long-Short Diagnostic |
| --- | ---: | ---: |
| `2022` | `-0.89%` | `-7.91%` |
| `2023` | `+15.25%` | `-3.63%` |
| `2024` | `+40.65%` | `+8.14%` |
| `2025` | `+2.08%` | `-16.84%` |
| `2026` | `-11.40%` | `+0.07%` |

### Cost Sensitivity (Long-Only Net Sharpe)
- `0.00 bps`: `+0.68`
- `5.00 bps`: `+0.67`
- `10.00 bps`: `+0.65`
- `13.61 bps`: `+0.64`
- `20.00 bps`: `+0.61`
- `25.00 bps`: `+0.60`

### Comparison Against Existing Baselines (`results/performance_summary.json`)
- **Equal-Weight Buy & Hold** (5-year CV): Net Sharpe `+1.14`, Max Drawdown `-16.82%`.
- **5-Day Reversal**: IC `+0.0390` ($t = +3.94$), Net Sharpe `+0.56`.
- **Low-Turnover Reversal**: IC `+0.0190` ($t = +1.77$), Net Sharpe `+0.72`.
- **Conclusion**: Standalone 12–1 monthly cross-sectional momentum does **not** demonstrate statistically significant alpha on this 50-stock NSE large-cap sample (`IC = -0.0154`, $t = -0.55$) and trails Equal-Weight Buy & Hold (`+0.64` vs `+1.14` Sharpe).
