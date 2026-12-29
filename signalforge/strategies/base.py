from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


STANDARD_SIGNAL_COLUMNS = [
    "timestamp",
    "symbol",
    "signal",
    "rank",
    "long_weight",
    "long_short_weight",
    "is_rebalance_date",
]


class BaseStrategy(ABC):
    """Abstract base contract for deterministic research strategies."""

    name: str = "base_strategy"

    @abstractmethod
    def generate_signals(
        self,
        df: pd.DataFrame,
        membership_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Generate deterministic cross-sectional signals and target weights."""
        raise NotImplementedError
