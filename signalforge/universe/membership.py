from __future__ import annotations

import pandas as pd

from signalforge.universe.models import (
    POINT_IN_TIME_TAG,
    MembershipRecord,
    UniverseSnapshot,
)


def _normalize_membership_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and timestamps for point-in-time membership tables."""
    if df.empty:
        return pd.DataFrame(columns=["symbol", "effective_date", "exit_date", "available_date", "index_name"])

    work = df.copy()
    if "effective_date" not in work.columns and "start_date" in work.columns:
        work["effective_date"] = work["start_date"]
    if "exit_date" not in work.columns and "end_date" in work.columns:
        work["exit_date"] = work["end_date"]

    if "symbol" not in work.columns or "effective_date" not in work.columns:
        raise ValueError("Membership table must contain 'symbol' and 'effective_date' (or 'start_date').")

    work["symbol"] = work["symbol"].astype(str).str.strip()
    work["effective_date"] = pd.to_datetime(work["effective_date"]).dt.normalize()
    if "exit_date" in work.columns:
        work["exit_date"] = pd.to_datetime(work["exit_date"], errors="coerce").dt.normalize()
    else:
        work["exit_date"] = pd.NaT

    if "available_date" in work.columns:
        work["available_date"] = pd.to_datetime(work["available_date"], errors="coerce").dt.normalize()
    else:
        work["available_date"] = pd.NaT

    if "index_name" not in work.columns:
        work["index_name"] = "NIFTY50"
    else:
        work["index_name"] = work["index_name"].fillna("NIFTY50").astype(str)

    return work[["symbol", "effective_date", "exit_date", "available_date", "index_name"]].sort_values(
        ["effective_date", "symbol"]
    ).reset_index(drop=True)


class PointInTimeMembership:
    """Point-in-time universe membership ledger using effective and availability dates."""

    def __init__(self, records_df: pd.DataFrame):
        self._df = _normalize_membership_df(records_df)

    @classmethod
    def from_records(cls, records: list[MembershipRecord]) -> "PointInTimeMembership":
        rows = [
            {
                "symbol": r.symbol,
                "effective_date": r.effective_date,
                "exit_date": r.exit_date,
                "available_date": r.available_date,
                "index_name": r.index_name,
            }
            for r in records
        ]
        return cls(pd.DataFrame(rows))

    @classmethod
    def from_csv(cls, path: str) -> "PointInTimeMembership":
        df = pd.read_csv(path)
        return cls(df)

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._df.copy()

    def _active_mask(self, as_of: pd.Timestamp, index_name: str | None = None) -> pd.Series:
        dt = pd.to_datetime(as_of).normalize()
        mask = self._df["effective_date"] <= dt
        has_avail = self._df["available_date"].notna()
        mask = mask & (~has_avail | (self._df["available_date"] <= dt))
        has_exit = self._df["exit_date"].notna()
        mask = mask & (~has_exit | (dt <= self._df["exit_date"]))
        if index_name is not None:
            mask = mask & (self._df["index_name"] == index_name)
        return mask

    def is_member(self, symbol: str, as_of: pd.Timestamp | str, index_name: str | None = None) -> bool:
        if self._df.empty:
            return False
        mask = self._active_mask(pd.to_datetime(as_of), index_name=index_name) & (self._df["symbol"] == symbol)
        return bool(mask.any())

    def get_members(self, as_of: pd.Timestamp | str, index_name: str | None = None) -> list[str]:
        if self._df.empty:
            return []
        mask = self._active_mask(pd.to_datetime(as_of), index_name=index_name)
        return sorted(self._df.loc[mask, "symbol"].unique().tolist())

    def get_snapshot(
        self,
        as_of: pd.Timestamp | str,
        market_df: pd.DataFrame | None = None,
        index_name: str = "NIFTY50",
    ) -> UniverseSnapshot:
        dt = pd.to_datetime(as_of).normalize()
        members = self.get_members(dt, index_name=index_name)
        missing: list[str] = []
        if market_df is not None and not market_df.empty and {"timestamp", "symbol"}.issubset(market_df.columns):
            ts_norm = pd.to_datetime(market_df["timestamp"]).dt.normalize()
            present = set(market_df.loc[ts_norm == dt, "symbol"].astype(str).tolist())
            missing = [s for s in members if s not in present]

        return UniverseSnapshot(
            as_of=dt,
            index_name=index_name,
            symbols=tuple(members),
            is_point_in_time=True,
            readiness_tag=POINT_IN_TIME_TAG,
            missing_data_symbols=tuple(sorted(missing)),
        )

    def filter_market_data(
        self,
        market_df: pd.DataFrame,
        timestamp_col: str = "timestamp",
        symbol_col: str = "symbol",
        index_name: str | None = None,
    ) -> pd.DataFrame:
        """Filter EOD market rows strictly to point-in-time eligible (date, symbol) pairs."""
        if market_df.empty or self._df.empty:
            return market_df.iloc[0:0].copy()

        work = market_df.copy()
        work["_dt_norm"] = pd.to_datetime(work[timestamp_col]).dt.normalize()
        mem = self._df if index_name is None else self._df[self._df["index_name"] == index_name]

        merged = work.merge(
            mem[["symbol", "effective_date", "exit_date", "available_date"]].rename(columns={"symbol": symbol_col}),
            on=symbol_col,
            how="inner",
        )
        eligible = (merged["_dt_norm"] >= merged["effective_date"]) & (
            merged["available_date"].isna() | (merged["_dt_norm"] >= merged["available_date"])
        ) & (
            merged["exit_date"].isna() | (merged["_dt_norm"] <= merged["exit_date"])
        )
        drop_cols = ["_dt_norm", "effective_date", "exit_date", "available_date"]
        return merged.loc[eligible].drop(columns=drop_cols).drop_duplicates().sort_values([timestamp_col, symbol_col]).reset_index(drop=True)
