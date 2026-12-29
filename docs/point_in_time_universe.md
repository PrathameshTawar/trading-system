# Point-in-Time NSE Universe Architecture

## Why This Exists
SignalForge's historical `data/eod.csv` (2021–2026, 50 symbols) uses current index constituents backfilled across the full history. Without historical inclusion/exclusion dates, backtests suffer from **survivorship bias**.

## Package Overview (`signalforge/universe/`)
- `models.py`: Defines `MembershipRecord`, `UniverseSnapshot`, `UniverseValidationReport`, and readiness tags (`POINT_IN_TIME_VERIFIED`, `SURVIVORSHIP_BIASED_EXPLORATORY`).
- `membership.py`: `PointInTimeMembership` evaluates eligibility using `effective_date <= as_of <= exit_date` and optional `available_date <= as_of`, retaining removed stocks in historical windows and excluding future entrants.
- `providers.py`:
  - `PointInTimeUniverseProvider`: Backed by verified historical membership records; raises `FileNotFoundError` if missing rather than manufacturing history.
  - `FixedExploratoryUniverseProvider`: Wraps fixed symbol lists and explicitly tags every snapshot `SURVIVORSHIP_BIASED_EXPLORATORY`.
- `validation.py`: `validate_membership_table` checks schema, date ordering (`exit_date >= effective_date`), `available_date` delays, and overlapping intervals.

## Usage
```python
from signalforge.universe import load_universe_provider

provider = load_universe_provider(
    membership_path="data/nifty50_membership.csv",  # optional
    fallback_symbols=["RELIANCE", "TCS"],
)
snapshot = provider.get_universe("2022-01-03", market_df=eod_df)
print(snapshot.readiness_tag, snapshot.missing_data_symbols)
```
