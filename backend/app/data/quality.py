from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("timestamp", "asset_id", "open", "high", "low", "close", "volume")
FREQUENCY_MINUTES = {
    "1m": 1, "1min": 1, "1-minute": 1,
    "5m": 5, "5min": 5, "5-minute": 5,
    "15m": 15, "15min": 15,
    "30m": 30, "30min": 30,
    "1h": 60, "1hour": 60, "hourly": 60,
    "4h": 240, "4hour": 240,
}


def build_dataset_quality_report(dataframe: pd.DataFrame, frequency: str) -> dict[str, Any]:
    """Assess persisted OHLCV rows without modifying, sorting, or dropping source data."""
    total = int(len(dataframe))
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        return {
            "status": "failed",
            "row_count": total,
            "valid_rows": 0,
            "invalid_rows": total,
            "validity_percentage": 0.0,
            "duplicate_rows": 0,
            "missing_values_by_column": {},
            "missing_by_column": {},
            "time_coverage": {"status": "not_assessed", "note": "Required columns are missing.", "per_asset": []},
            "suspicious_price_movements": {"note": "Required columns are missing.", "per_asset": []},
            "limitations": ["No row-level assessment was possible because the schema is incomplete."],
        }

    frame = dataframe.loc[:, REQUIRED_COLUMNS].copy()
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    assets = frame["asset_id"].astype("string").str.strip()
    numeric = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    numeric_values = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite = pd.Series(np.isfinite(numeric_values).all(axis=1), index=frame.index)
    missing_by_column = {
        "timestamp": int(timestamps.isna().sum()),
        "asset_id": int((assets.isna() | assets.eq("")).sum()),
        **{column: int(pd.to_numeric(frame[column], errors="coerce").isna().sum())
           for column in ("open", "high", "low", "close", "volume")},
    }

    valid_identity = timestamps.notna() & assets.notna() & assets.ne("")
    positive_prices = (numeric[["open", "high", "low", "close"]] > 0).all(axis=1)
    nonnegative_volume = numeric["volume"] >= 0
    ohlc_valid = (
        (numeric["high"] >= numeric[["open", "close", "low"]].max(axis=1))
        & (numeric["low"] <= numeric[["open", "close"]].min(axis=1))
    )
    structural_valid = valid_identity & finite & positive_prices & nonnegative_volume & ohlc_valid

    duplicate_mask = pd.Series(False, index=frame.index)
    usable_keys = valid_identity
    if usable_keys.any():
        duplicate_mask.loc[usable_keys] = pd.DataFrame({
            "asset_id": assets.loc[usable_keys],
            "timestamp": timestamps.loc[usable_keys],
        }).duplicated(keep=False).to_numpy()

    valid_mask = structural_valid & ~duplicate_mask
    valid_rows = int(valid_mask.sum())
    invalid_rows = total - valid_rows
    validity = round((valid_rows / total) * 100.0, 2) if total else 0.0
    duplicate_rows = int(duplicate_mask.sum())

    interval_minutes = FREQUENCY_MINUTES.get(str(frequency).strip().lower())
    coverage_assets: list[dict[str, Any]] = []
    if interval_minutes is None:
        time_coverage = {
            "status": "not_assessed",
            "note": "Frequency is not a recognized fixed interval; expected market-session gaps are not modeled.",
            "per_asset": [],
        }
    else:
        expected_ns = interval_minutes * 60 * 1_000_000_000
        for asset in sorted(assets[valid_identity].dropna().unique().tolist()):
            asset_times = timestamps[(assets == asset) & timestamps.notna()].drop_duplicates().sort_values()
            if len(asset_times) < 2:
                missing_intervals = 0
            else:
                deltas = asset_times.diff().dropna().astype("timedelta64[ns]").astype("int64")
                missing_intervals = int(np.maximum(np.floor(deltas / expected_ns).astype(int) - 1, 0).sum())
            coverage_assets.append({
                "asset_id": str(asset),
                "observed_timestamps": int(len(asset_times)),
                "estimated_missing_intervals": missing_intervals,
            })
        time_coverage = {
            "status": "estimated",
            "note": "Gap estimates assume a continuous fixed-interval series. Exchange closures, outages, and source-specific session rules are not modeled.",
            "interval_minutes": interval_minutes,
            "per_asset": coverage_assets,
        }

    suspicious_assets: list[dict[str, Any]] = []
    for asset in sorted(assets[valid_identity].dropna().unique().tolist()):
        mask = (assets == asset) & timestamps.notna() & (numeric["close"] > 0)
        ordered = pd.DataFrame({"timestamp": timestamps[mask], "close": numeric.loc[mask, "close"]}).sort_values("timestamp")
        returns = ordered["close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(returns) < 5:
            flagged = 0
        else:
            center = float(returns.median())
            mad = float((returns - center).abs().median())
            robust_scale = 1.4826 * mad
            threshold = max(8.0 * robust_scale, 0.10)
            flagged = int(((returns - center).abs() > threshold).sum())
        suspicious_assets.append({
            "asset_id": str(asset),
            "observations": int(len(returns)),
            "flagged_returns": flagged,
        })

    flagged_total = sum(item["flagged_returns"] for item in suspicious_assets)
    gaps_total = sum(item["estimated_missing_intervals"] for item in coverage_assets)
    status = "failed" if invalid_rows else ("warning" if flagged_total or gaps_total else "passed")
    limitations = [
        "Structural validity does not prove that prices match the exchange or an independent trusted source.",
        "Suspicious price movements are review flags, not proof of bad data; genuine market jumps must be retained.",
        "Gap counts are estimates and may include legitimate market closures or source-specific missing intervals.",
        "The report does not impute, delete, reorder, or otherwise correct uploaded observations.",
    ]
    return {
        "status": status,
        "row_count": total,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "validity_percentage": validity,
        "duplicate_rows": duplicate_rows,
        "ohlc_invalid_rows": int((~ohlc_valid & valid_identity & finite).sum()),
        "missing_values_by_column": missing_by_column,
        "missing_by_column": missing_by_column,
        "time_coverage": time_coverage,
        "suspicious_price_movements": {
            "note": "Robust return outlier flags are for review only. Genuine market jumps must be retained.",
            "flagged_returns": flagged_total,
            "per_asset": suspicious_assets,
        },
        "limitations": limitations,
    }
