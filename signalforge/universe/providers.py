from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from signalforge.universe.membership import PointInTimeMembership
from signalforge.universe.models import (
    SURVIVORSHIP_BIASED_TAG,
    UniverseSnapshot,
)


class UniverseProvider(ABC):
    """Abstract interface for historical and exploratory universe providers."""

    is_point_in_time: bool = False
    readiness_tag: str = SURVIVORSHIP_BIASED_TAG

    @abstractmethod
    def get_universe(
        self,
        as_of: pd.Timestamp | str,
        market_df: pd.DataFrame | None = None,
    ) -> UniverseSnapshot:
        """Return the universe snapshot for as_of."""
        raise NotImplementedError


class PointInTimeUniverseProvider(UniverseProvider):
    """Universe provider backed by explicit point-in-time historical membership records."""

    is_point_in_time = True
    readiness_tag = "POINT_IN_TIME_VERIFIED"

    def __init__(self, membership: PointInTimeMembership, index_name: str = "NIFTY50"):
        self.membership = membership
        self.index_name = index_name

    @classmethod
    def from_csv(cls, path: str | Path, index_name: str = "NIFTY50") -> "PointInTimeUniverseProvider":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"Point-in-time membership file not found: {p}. "
                "Refusing to manufacture historical membership from current constituents."
            )
        return cls(PointInTimeMembership.from_csv(str(p)), index_name=index_name)

    def get_universe(
        self,
        as_of: pd.Timestamp | str,
        market_df: pd.DataFrame | None = None,
    ) -> UniverseSnapshot:
        return self.membership.get_snapshot(as_of=as_of, market_df=market_df, index_name=self.index_name)


class FixedExploratoryUniverseProvider(UniverseProvider):
    """Fallback fixed-symbol universe provider explicitly tagged as survivorship-biased."""

    is_point_in_time = False
    readiness_tag = SURVIVORSHIP_BIASED_TAG

    def __init__(self, symbols: list[str] | tuple[str, ...], index_name: str = "NIFTY50_FIXED_EXPLORATORY"):
        self.symbols = tuple(sorted({str(s).strip() for s in symbols if str(s).strip()}))
        self.index_name = index_name

    def get_universe(
        self,
        as_of: pd.Timestamp | str,
        market_df: pd.DataFrame | None = None,
    ) -> UniverseSnapshot:
        dt = pd.to_datetime(as_of).normalize()
        missing: list[str] = []
        if market_df is not None and not market_df.empty and {"timestamp", "symbol"}.issubset(market_df.columns):
            ts_norm = pd.to_datetime(market_df["timestamp"]).dt.normalize()
            present = set(market_df.loc[ts_norm == dt, "symbol"].astype(str).tolist())
            missing = [s for s in self.symbols if s not in present]

        return UniverseSnapshot(
            as_of=dt,
            index_name=self.index_name,
            symbols=self.symbols,
            is_point_in_time=False,
            readiness_tag=SURVIVORSHIP_BIASED_TAG,
            missing_data_symbols=tuple(sorted(missing)),
        )


def load_universe_provider(
    membership_path: str | Path | None = None,
    fallback_symbols: list[str] | tuple[str, ...] | None = None,
    index_name: str = "NIFTY50",
) -> UniverseProvider:
    """Load point-in-time provider when available, else return an explicit exploratory provider."""
    if membership_path is not None and Path(membership_path).exists():
        return PointInTimeUniverseProvider.from_csv(membership_path, index_name=index_name)
    return FixedExploratoryUniverseProvider(fallback_symbols or [])
