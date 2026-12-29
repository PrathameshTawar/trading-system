import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from signalforge.strategies.cross_sectional_momentum import (
    CrossSectionalMomentumStrategy,
    backtest_monthly_momentum,
)


def _make_panel(n_days: int = 320, symbols: tuple[str, ...] = ("AAA", "BBB", "CCC", "DDD", "EEE")) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    drifts = {s: 0.0002 * (i + 1) for i, s in enumerate(symbols)}
    for sym in symbols:
        px = 100.0
        for d in dates:
            px = px * (1.0 + drifts[sym])
            rows.append({
                "timestamp": d,
                "symbol": sym,
                "open": px * 0.999,
                "high": px * 1.01,
                "low": px * 0.99,
                "close": px,
                "adj_close": px,
                "volume": 100_000,
            })
    return pd.DataFrame(rows)


def test_momentum_formula_and_skip_month():
    df = _make_panel(n_days=270, symbols=("AAA", "BBB"))
    strat = CrossSectionalMomentumStrategy(lookback_sessions=252, skip_sessions=21)
    sig_orig = strat.compute_momentum_scores(df)

    # Exact formula check on last date for AAA
    aaa = df[df["symbol"] == "AAA"].sort_values("timestamp").reset_index(drop=True)
    expected_m = aaa.loc[269 - 21, "adj_close"] / aaa.loc[269 - 252, "adj_close"] - 1.0
    actual_m = sig_orig[(sig_orig["symbol"] == "AAA") & (sig_orig["timestamp"] == aaa.loc[269, "timestamp"])]["signal"].iloc[0]
    assert np.isclose(actual_m, expected_m, atol=1e-12)

    # Mutate the most recent 21 sessions: momentum score on the final day must NOT change
    df_mut = df.copy()
    cutoff = sorted(df["timestamp"].unique())[-21]
    df_mut.loc[df_mut["timestamp"] > cutoff, "adj_close"] *= 5.0
    sig_mut = strat.compute_momentum_scores(df_mut)
    last_ts = aaa.loc[269, "timestamp"]
    m_mut = sig_mut[(sig_mut["symbol"] == "AAA") & (sig_mut["timestamp"] == last_ts)]["signal"].iloc[0]
    assert np.isclose(m_mut, expected_m, atol=1e-12)


def test_ranking_and_deterministic_ties():
    dates = pd.bdate_range("2024-01-01", periods=30)
    rows = []
    # Identical prices for ZZZ and AAA -> exact tie; AAA must rank before ZZZ deterministically
    for sym, mult in [("ZZZ", 1.0), ("AAA", 1.0), ("MMM", 2.0)]:
        for i, d in enumerate(dates):
            px = 100.0 * ((1.0 + 0.01 * mult) ** i)
            rows.append({"timestamp": d, "symbol": sym, "open": px, "close": px, "adj_close": px})
    df = pd.DataFrame(rows)
    strat = CrossSectionalMomentumStrategy(lookback_sessions=10, skip_sessions=2, long_quantile=0.34, short_quantile=0.34)
    out = strat.generate_signals(df)
    last = out[out["timestamp"] == dates[-1]].set_index("symbol")
    assert last.loc["MMM", "rank"] == 1.0
    assert last.loc["AAA", "rank"] == 2.0
    assert last.loc["ZZZ", "rank"] == 3.0


def test_insufficient_history_and_missing_observations():
    df = _make_panel(n_days=260, symbols=("LONG_HIST", "SHORT_HIST"))
    # Drop first 50 days of SHORT_HIST -> < 252 sessions total
    first_50 = sorted(df["timestamp"].unique())[:50]
    df = df[~((df["symbol"] == "SHORT_HIST") & (df["timestamp"].isin(first_50)))].copy()
    # Inject a NaN on day 10 of LONG_HIST -> must not forward-fill
    day_10 = sorted(df["timestamp"].unique())[10]
    df.loc[(df["symbol"] == "LONG_HIST") & (df["timestamp"] == day_10), "adj_close"] = np.nan

    strat = CrossSectionalMomentumStrategy(lookback_sessions=252, skip_sessions=21)
    out = strat.generate_signals(df)
    assert out[out["symbol"] == "SHORT_HIST"]["signal"].isna().all()
    assert (out[out["symbol"] == "SHORT_HIST"]["long_weight"] == 0.0).all()


def test_no_lookahead_future_prices_and_reproducibility():
    df = _make_panel(n_days=300, symbols=("AAA", "BBB", "CCC", "DDD", "EEE"))
    strat = CrossSectionalMomentumStrategy(lookback_sessions=60, skip_sessions=5)
    out1 = strat.generate_signals(df)
    out2 = strat.generate_signals(df)
    assert_frame_equal(out1, out2)

    cut_date = sorted(df["timestamp"].unique())[200]
    df_fut = df.copy()
    df_fut.loc[df_fut["timestamp"] > cut_date, "adj_close"] *= 0.25
    out_fut = strat.generate_signals(df_fut)

    cols = ["timestamp", "symbol", "signal", "rank", "long_weight", "long_short_weight"]
    assert_frame_equal(
        out1[out1["timestamp"] <= cut_date][cols].reset_index(drop=True),
        out_fut[out_fut["timestamp"] <= cut_date][cols].reset_index(drop=True),
    )


def test_monthly_rebalance_execution_timing_and_costs():
    df = _make_panel(n_days=320, symbols=("AAA", "BBB", "CCC", "DDD", "EEE"))
    strat = CrossSectionalMomentumStrategy(lookback_sessions=60, skip_sessions=5)
    sig = strat.generate_signals(df)

    # Between rebalance dates, weights must stay constant for any symbol present
    rebal_dates = sorted(sig[sig["is_rebalance_date"]]["timestamp"].unique())
    assert len(rebal_dates) >= 3
    between = sig[(sig["timestamp"] > rebal_dates[1]) & (sig["timestamp"] < rebal_dates[2])]
    if not between.empty:
        # Each symbol's weight on non-rebalance days matches its weight on rebal_dates[1]
        ref_w = sig[sig["timestamp"] == rebal_dates[1]].set_index("symbol")["long_weight"]
        for _, row in between.iterrows():
            assert np.isclose(row["long_weight"], ref_w[row["symbol"]])

    # Execution timing: changing open on the rebalance signal date itself must not alter backtest returns
    sig_same_close = sig.copy()
    sig_same_close.loc[sig_same_close["is_rebalance_date"], "open"] *= 10.0
    bt_orig = backtest_monthly_momentum(sig, weight_col="long_weight", cost_bps=13.61)
    bt_mut = backtest_monthly_momentum(sig_same_close, weight_col="long_weight", cost_bps=13.61)
    assert np.isclose(bt_orig["net_return"], bt_mut["net_return"], atol=1e-12)

    # Higher costs must reduce net returns
    bt_zero = backtest_monthly_momentum(sig, weight_col="long_weight", cost_bps=0.0)
    bt_high = backtest_monthly_momentum(sig, weight_col="long_weight", cost_bps=25.0)
    assert bt_high["net_return"] <= bt_zero["net_return"]
