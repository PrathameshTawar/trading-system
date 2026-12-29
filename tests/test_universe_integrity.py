import pandas as pd

from signalforge.strategies.cross_sectional_momentum import CrossSectionalMomentumStrategy
from signalforge.validation.universe_integrity import (
    SURVIVORSHIP_TAG,
    assess_universe_readiness,
    filter_eligible_universe,
)


def test_universe_readiness_levels():
    dates = pd.bdate_range("2024-01-01", periods=10)
    df = pd.DataFrame({
        "timestamp": list(dates) * 2,
        "symbol": ["AAA"] * 10 + ["BBB"] * 10,
        "close": [100.0] * 20,
        "adj_close": [100.0] * 20,
    })

    rep_c = assess_universe_readiness(df, membership_df=None)
    assert rep_c.level == "C"
    assert rep_c.research_tag == SURVIVORSHIP_TAG
    assert rep_c.is_survivorship_biased is True

    membership = pd.DataFrame({
        "symbol": ["AAA", "BBB"],
        "start_date": ["2024-01-01", "2024-01-01"],
        "end_date": [pd.NaT, pd.NaT],
    })
    rep_a = assess_universe_readiness(df, membership_df=membership)
    assert rep_a.level == "A"
    assert rep_a.is_survivorship_biased is False


def test_point_in_time_membership_excludes_future_entrants():
    dates = pd.bdate_range("2024-01-01", periods=40)
    rows = []
    for sym in ["INCUMBENT", "FUTURE_ENTRANT"]:
        for t, d in enumerate(dates):
            px = 100.0 + t
            rows.append({"timestamp": d, "symbol": sym, "open": px, "close": px, "adj_close": px})
    df = pd.DataFrame(rows)

    # FUTURE_ENTRANT only joins the index on day 20
    membership = pd.DataFrame({
        "symbol": ["INCUMBENT", "FUTURE_ENTRANT"],
        "start_date": [dates[0], dates[20]],
        "end_date": [pd.NaT, pd.NaT],
    })

    filtered = filter_eligible_universe(df, membership_df=membership)
    early = filtered[filtered["timestamp"] < dates[20]]
    assert "FUTURE_ENTRANT" not in set(early["symbol"])

    strat = CrossSectionalMomentumStrategy(lookback_sessions=10, skip_sessions=2)
    sig = strat.generate_signals(df, membership_df=membership)
    early_sig = sig[sig["timestamp"] < dates[20]]
    assert "FUTURE_ENTRANT" not in set(early_sig["symbol"])
