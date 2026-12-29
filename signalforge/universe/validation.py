from __future__ import annotations

import pandas as pd

from signalforge.universe.models import (
    POINT_IN_TIME_TAG,
    SURVIVORSHIP_BIASED_TAG,
    UniverseValidationReport,
)


def validate_membership_table(df: pd.DataFrame | None) -> UniverseValidationReport:
    """Validate point-in-time membership records without guessing missing history."""
    if df is None or df.empty:
        return UniverseValidationReport(
            is_valid=False,
            readiness_level="C",
            readiness_tag=SURVIVORSHIP_BIASED_TAG,
            n_records=0,
            n_symbols=0,
            errors=["No point-in-time historical membership records provided."],
            warnings=["Historical universe is unverified; treat backtests as SURVIVORSHIP_BIASED_EXPLORATORY."],
        )

    work = df.copy()
    if "effective_date" not in work.columns and "start_date" in work.columns:
        work["effective_date"] = work["start_date"]
    if "exit_date" not in work.columns and "end_date" in work.columns:
        work["exit_date"] = work["end_date"]

    errors: list[str] = []
    warnings: list[str] = []

    if "symbol" not in work.columns:
        errors.append("Missing required column 'symbol'.")
    if "effective_date" not in work.columns:
        errors.append("Missing required column 'effective_date' (or 'start_date').")

    if errors:
        return UniverseValidationReport(
            is_valid=False,
            readiness_level="C",
            readiness_tag=SURVIVORSHIP_BIASED_TAG,
            n_records=int(len(work)),
            n_symbols=0,
            errors=errors,
            warnings=warnings,
        )

    if work["symbol"].isna().any() or (work["symbol"].astype(str).str.strip() == "").any():
        errors.append("Membership table contains empty or null symbol values.")

    eff = pd.to_datetime(work["effective_date"], errors="coerce")
    if eff.isna().any():
        errors.append("Membership table contains invalid or null 'effective_date' values.")

    if "exit_date" in work.columns:
        ext = pd.to_datetime(work["exit_date"], errors="coerce")
        bad_range = eff.notna() & ext.notna() & (ext < eff)
        if bad_range.any():
            errors.append(f"Found {int(bad_range.sum())} membership record(s) with exit_date < effective_date.")

    if "available_date" in work.columns:
        avail = pd.to_datetime(work["available_date"], errors="coerce")
        delayed_avail = eff.notna() & avail.notna() & (avail > eff)
        if delayed_avail.any():
            warnings.append(
                f"Found {int(delayed_avail.sum())} record(s) where available_date > effective_date; "
                "membership will be gated on max(effective_date, available_date)."
            )

    # Check overlapping intervals per (symbol, index_name)
    if "index_name" not in work.columns:
        work["index_name"] = "NIFTY50"
    work["_eff"] = eff
    work["_ext"] = pd.to_datetime(work["exit_date"], errors="coerce") if "exit_date" in work.columns else pd.NaT

    for (sym, idx), grp in work.groupby(["symbol", "index_name"], observed=True):
        if len(grp) <= 1:
            continue
        sorted_g = grp.sort_values("_eff").reset_index(drop=True)
        for i in range(len(sorted_g) - 1):
            curr_ext = sorted_g.loc[i, "_ext"]
            next_eff = sorted_g.loc[i + 1, "_eff"]
            if pd.isna(curr_ext) or (pd.notna(next_eff) and curr_ext >= next_eff):
                errors.append(f"Overlapping membership intervals detected for {sym} ({idx}).")
                break

    is_valid = len(errors) == 0
    return UniverseValidationReport(
        is_valid=is_valid,
        readiness_level="A" if is_valid else "C",
        readiness_tag=POINT_IN_TIME_TAG if is_valid else SURVIVORSHIP_BIASED_TAG,
        n_records=int(len(work)),
        n_symbols=int(work["symbol"].astype(str).str.strip().nunique()),
        errors=errors,
        warnings=warnings,
    )
