import pandas as pd
import pytest

from signalforge.universe import (
    POINT_IN_TIME_TAG,
    SURVIVORSHIP_BIASED_TAG,
    FixedExploratoryUniverseProvider,
    PointInTimeMembership,
    PointInTimeUniverseProvider,
    load_universe_provider,
)


def test_missing_membership_file_raises_and_never_manufactures_history(tmp_path):
    missing_path = tmp_path / "nonexistent_membership.csv"
    with pytest.raises(FileNotFoundError, match="Refusing to manufacture"):
        PointInTimeUniverseProvider.from_csv(missing_path)


def test_fixed_exploratory_provider_is_explicitly_labeled():
    provider = load_universe_provider(
        membership_path=None,
        fallback_symbols=["RELIANCE", "TCS", "BEL"],
    )
    assert isinstance(provider, FixedExploratoryUniverseProvider)
    snap = provider.get_universe("2021-10-04")
    assert snap.is_point_in_time is False
    assert snap.readiness_tag == SURVIVORSHIP_BIASED_TAG
    assert snap.symbols == ("BEL", "RELIANCE", "TCS")


def test_pit_snapshot_reports_missing_market_data_explicitly():
    mem = PointInTimeMembership(pd.DataFrame({
        "symbol": ["RELIANCE", "DELISTED_CO"],
        "effective_date": ["2020-01-01", "2020-01-01"],
        "exit_date": [pd.NaT, "2021-06-30"],
    }))
    provider = PointInTimeUniverseProvider(mem)
    market_df = pd.DataFrame({
        "timestamp": ["2021-05-01"],
        "symbol": ["RELIANCE"],
        "close": [2000.0],
    })
    snap = provider.get_universe("2021-05-01", market_df=market_df)
    assert snap.is_point_in_time is True
    assert snap.readiness_tag == POINT_IN_TIME_TAG
    assert snap.symbols == ("DELISTED_CO", "RELIANCE")
    assert snap.missing_data_symbols == ("DELISTED_CO",)
