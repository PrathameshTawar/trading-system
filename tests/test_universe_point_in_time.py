import pandas as pd

from signalforge.universe import PointInTimeMembership


def test_effective_and_available_date_gating():
    df = pd.DataFrame({
        "symbol": ["OLD_CO", "NEW_CO"],
        "effective_date": ["2020-01-01", "2023-03-31"],
        "available_date": ["2020-01-01", "2023-04-03"],
        "exit_date": ["2023-03-30", pd.NaT],
    })
    mem = PointInTimeMembership(df)

    # Before OLD_CO exit: only OLD_CO is eligible
    assert mem.get_members("2023-03-15") == ["OLD_CO"]
    # Between NEW_CO effective_date and available_date: NEW_CO not yet known/available
    assert mem.get_members("2023-03-31") == []
    # On and after available_date: NEW_CO is eligible, OLD_CO remains removed
    assert mem.get_members("2023-04-03") == ["NEW_CO"]


def test_removed_stock_retained_in_past_and_future_changes_never_leak():
    base_df = pd.DataFrame({
        "symbol": ["INFY", "ZEEL"],
        "effective_date": ["2019-01-01", "2019-01-01"],
        "exit_date": [pd.NaT, "2020-09-25"],
    })
    mem_base = PointInTimeMembership(base_df)

    # Future membership additions/removals after 2021-01-01
    future_df = pd.concat([
        base_df,
        pd.DataFrame({
            "symbol": ["BEL", "SHRIRAMFIN"],
            "effective_date": ["2024-09-30", "2024-03-28"],
            "exit_date": [pd.NaT, pd.NaT],
        }),
    ], ignore_index=True)
    mem_future = PointInTimeMembership(future_df)

    # Past snapshots in 2020 and 2021 must be identical
    for dt in ["2020-06-01", "2020-09-25", "2020-10-01", "2021-06-01"]:
        assert mem_base.get_members(dt) == mem_future.get_members(dt)

    # ZEEL was present in 2020-06-01 even though removed later
    assert "ZEEL" in mem_future.get_members("2020-06-01")
    assert "ZEEL" not in mem_future.get_members("2020-10-01")


def test_filter_market_data_respects_point_in_time_windows():
    mem = PointInTimeMembership(pd.DataFrame({
        "symbol": ["INCUMBENT", "ENTRANT"],
        "effective_date": ["2024-01-01", "2024-01-10"],
        "exit_date": ["2024-01-12", pd.NaT],
    }))
    market = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-05", "2024-01-10", "2024-01-15"] * 2),
        "symbol": ["INCUMBENT"] * 3 + ["ENTRANT"] * 3,
        "close": [100.0] * 6,
    })
    filtered = mem.filter_market_data(market)
    pairs = set(zip(filtered["timestamp"].dt.strftime("%Y-%m-%d"), filtered["symbol"]))
    assert pairs == {
        ("2024-01-05", "INCUMBENT"),
        ("2024-01-10", "INCUMBENT"),
        ("2024-01-10", "ENTRANT"),
        ("2024-01-15", "ENTRANT"),
    }
