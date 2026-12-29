from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


SURVIVORSHIP_BIASED_TAG = "SURVIVORSHIP_BIASED_EXPLORATORY"
POINT_IN_TIME_TAG = "POINT_IN_TIME_VERIFIED"


@dataclass(frozen=True)
class MembershipRecord:
    """Single point-in-time index/universe membership interval for a security."""

    symbol: str
    effective_date: pd.Timestamp
    exit_date: pd.Timestamp | None = None
    available_date: pd.Timestamp | None = None
    index_name: str = "NIFTY50"
    source: str = "explicit"


@dataclass(frozen=True)
class UniverseSnapshot:
    """Eligible universe snapshot as of a specific historical trading date."""

    as_of: pd.Timestamp
    index_name: str
    symbols: tuple[str, ...]
    is_point_in_time: bool
    readiness_tag: str
    missing_data_symbols: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": str(pd.to_datetime(self.as_of).date()),
            "index_name": self.index_name,
            "n_symbols": len(self.symbols),
            "symbols": list(self.symbols),
            "is_point_in_time": bool(self.is_point_in_time),
            "readiness_tag": self.readiness_tag,
            "missing_data_symbols": list(self.missing_data_symbols),
        }


@dataclass(frozen=True)
class UniverseValidationReport:
    """Validation and readiness report for a universe membership dataset."""

    is_valid: bool
    readiness_level: str
    readiness_tag: str
    n_records: int
    n_symbols: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": bool(self.is_valid),
            "readiness_level": self.readiness_level,
            "readiness_tag": self.readiness_tag,
            "n_records": int(self.n_records),
            "n_symbols": int(self.n_symbols),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }
