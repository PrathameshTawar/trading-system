import numpy as np
import pandas as pd

from signalforge.strategies import (
    STANDARD_SIGNAL_COLUMNS,
    BaseStrategy,
    get_strategy,
    list_strategies,
)


def test_strategy_registry_and_contract():
    names = list_strategies()
    assert "cross_sectional_momentum_12_1" in names
    strat = get_strategy("cross_sectional_momentum_12_1", lookback_sessions=20, skip_sessions=5)
    assert isinstance(strat, BaseStrategy)

    dates = pd.bdate_range("2024-01-01", periods=60)
    rows = []
    for i, sym in enumerate(["S1", "S2", "S3", "S4", "S5"]):
        for t, d in enumerate(dates):
            px = 100.0 * ((1.0 + 0.001 * (i + 1)) ** t)
            rows.append({"timestamp": d, "symbol": sym, "open": px, "close": px, "adj_close": px})
    df = pd.DataFrame(rows)

    out = strat.generate_signals(df)
    for col in STANDARD_SIGNAL_COLUMNS:
        assert col in out.columns, f"Missing contract column: {col}"

    rebal_rows = out[out["is_rebalance_date"] & out["signal"].notna()]
    for _, grp in rebal_rows.groupby("timestamp"):
        assert np.isclose(grp["long_weight"].sum(), 1.0, atol=1e-9)
        assert np.isclose(grp["long_short_weight"].sum(), 0.0, atol=1e-9)
        assert (grp["long_weight"] >= 0.0).all()
        # No stock simultaneously long and short
        long_syms = set(grp[grp["long_short_weight"] > 0]["symbol"])
        short_syms = set(grp[grp["long_short_weight"] < 0]["symbol"])
        assert long_syms.isdisjoint(short_syms)
