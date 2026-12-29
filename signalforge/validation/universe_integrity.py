from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


SURVIVORSHIP_TAG = "SURVIVORSHIP_BIASED_EXPLORATORY"


@dataclass(frozen=True)
class UniverseReadinessReport:
    """Audit report describing point-in-time universe and price-adjustment readiness."""

    level: str
    research_tag: str
    is_survivorship_biased: bool
    has_point_in_time_membership: bool
    has_adjusted_prices: bool
    n_rows: int
    n_symbols: int
    start_date: str
    end_date: str
    missing_close_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "research_tag": self.research_tag,
            "is_survivorship_biased": self.is_survivorship_biased,
            "has_point_in_time_membership": self.has_point_in_time_membership,
            "has_adjusted_prices": self.has_adjusted_prices,
            "n_rows": self.n_rows,
            "n_symbols": self.n_symbols,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "missing_close_ratio": self.missing_close_ratio,
        }


def assess_universe_readiness(
    df: pd.DataFrame,
    membership_df: pd.DataFrame | None = None,
    price_col: str = "adj_close",
) -> UniverseReadinessReport:
    """Classify dataset readiness (Level A/B/C) before running historical cross-sectional research."""
    if df.empty or "timestamp" not in df.columns or "symbol" not in df.columns:
        return UniverseReadinessReport(
            level="C",
            research_tag=SURVIVORSHIP_TAG,
            is_survivorship_biased=True,
            has_point_in_time_membership=False,
            has_adjusted_prices=False,
            n_rows=0,
            n_symbols=0,
            start_date="",
            end_date="",
            missing_close_ratio=1.0,
        )

    ts = pd.to_datetime(df["timestamp"])
    has_pit = bool(
        membership_df is not None
        and not membership_df.empty
        and {"symbol", "start_date"}.issubset(membership_df.columns)
    )
    has_adj = bool(price_col in df.columns and df[price_col].notna().any())
    px_col = price_col if price_col in df.columns else "close"
    missing_ratio = float(df[px_col].isna().mean()) if px_col in df.columns else 1.0

    if has_pit and has_adj:
        level = "A"
        tag = "POINT_IN_TIME_VERIFIED"
        biased = False
    elif has_pit or has_adj:
        level = "C" if not has_pit else "B"
        tag = SURVIVORSHIP_TAG if not has_pit else "RESTRICTED_UNIVERSE_RESEARCH"
        biased = bool(not has_pit)
    else:
        level = "C"
        tag = SURVIVORSHIP_TAG
        biased = True

    return UniverseReadinessReport(
        level=level,
        research_tag=tag,
        is_survivorship_biased=biased,
        has_point_in_time_membership=has_pit,
        has_adjusted_prices=has_adj,
        n_rows=int(len(df)),
        n_symbols=int(df["symbol"].nunique()),
        start_date=str(ts.min().date()),
        end_date=str(ts.max().date()),
        missing_close_ratio=missing_ratio,
    )


def filter_eligible_universe(
    df: pd.DataFrame,
    membership_df: pd.DataFrame | None = None,
    timestamp_col: str = "timestamp",
    symbol_col: str = "symbol",
    price_col: str = "adj_close",
    min_history_sessions: int = 0,
) -> pd.DataFrame:
    """Filter market rows to point-in-time eligible securities without forward-filling.

    Parameters
    ----------
    df:
        EOD market DataFrame.
    membership_df:
        Optional DataFrame with columns ['symbol', 'start_date'] and optional 'end_date'.
        Rows outside [start_date, end_date] are excluded so future entrants never appear
        in historical portfolios.
    min_history_sessions:
        Minimum number of prior valid price sessions required for a symbol on date t.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out[timestamp_col] = pd.to_datetime(out[timestamp_col])
    out = out.sort_values([symbol_col, timestamp_col])

    px_col = price_col if price_col in out.columns else "close"
    if px_col in out.columns:
        out = out[out[px_col].notna() & (out[px_col] > 0)].copy()

    if membership_df is not None and not membership_df.empty:
        mem = membership_df.copy()
        mem["start_date"] = pd.to_datetime(mem["start_date"])
        if "end_date" in mem.columns:
            mem["end_date"] = pd.to_datetime(mem["end_date"])
        else:
            mem["end_date"] = pd.NaT

        merged = out.merge(
            mem[[symbol_col, "start_date", "end_date"]] if symbol_col in mem.columns else mem.rename(columns={"symbol": symbol_col})[[symbol_col, "start_date", "end_date"]],
            on=symbol_col,
            how="inner",
        )
        in_window = (merged[timestamp_col] >= merged["start_date"]) & (
            merged["end_date"].isna() | (merged[timestamp_col] <= merged["end_date"])
        )
        out = merged.loc[in_window].drop(columns=["start_date", "end_date"]).copy()

    if min_history_sessions > 0 and not out.empty:
        out = out.sort_values([symbol_col, timestamp_col])
        prior_sessions = out.groupby(symbol_col, observed=True).cumcount()
        out = out.loc[prior_sessions >= min_history_sessions].copy()

    return out.sort_values([timestamp_col, symbol_col]).reset_index(drop=True)
