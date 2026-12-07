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
    """Assess the supplied OHLCV rows without modifying or dropping observations."""
    total = int(len(dataframe))
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataframe.columns]
    if missing_columns:
        return {
            "status": "failed", "row_count": total, "validity_percentage": 0.0,
            "missing_columns": missing_columns, "message": "Required OHLCV columns are missing.",
            "limitations": ["No row-level assessment was possible because the schema is incomplete."],
        }

    frame = dataframe.loc[:, REQUIRED_COLUMNS].copy()
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    assets = frame["asset_id"].astype("string").str.strip()
    numeric = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
    finite = pd.Series(np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all(axis=1), index=frame.index)
    missing_by_column = {
        column: int(frame[column].isna().sum() + (pd.to_numeric(frame[column], errors="coerce").isna().sum() - frame[column].isna().sum()))
        if column in ("open", "high", "low", "close", "volume")
        else int(frame[column].isna().sum())
        for column in REQUIRED_COLUMNS
    }
    valid_identity = timestamps.notna() & assets.notna() & assets.ne("")
    valid_numeric = numeric.notna().all(axis=1) & finite
    positive_prices = (numeric[["open", "high", "low", "close"]] > 0).all(axis=1)
    nonnegative_volume = numeric["volume"] >= 0
    ohlc_valid = (
        (numeric["high"] >= numeric["low"])
        & (numeric["open"] >= numeric["low"]) & (numeric["open"] <= numeric["high"])
        & (numeric["close"] >= numeric["low"]) & (numeric["close"] <= numeric["high"])
    )
    row_valid = valid_identity & valid_numeric & positive_prices & nonnegative_volume & ohlc_valid
    duplicate_mask = pd.DataFrame({"timestamp": timestamps, "asset_id": assets}).duplicated(
        ["timestamp", "asset_id"], keep=False
    )
    duplicate_rows = int(duplicate_mask.sum())
    invalid_rows = int((~row_valid).sum())

    gap_results: list[dict[str, Any]] = []
    interval = FREQUENCY_MINUTES.get(str(frequency).strip().lower())
    if interval and total:
        expected_delta = pd.Timedelta(minutes=interval)
        for asset, group in pd.DataFrame({"asset_id": assets, "timestamp": timestamps}).dropna().groupby("asset_id"):
            ordered = group["timestamp"].drop_duplicates().sort_values()
            if len(ordered) < 2:
                missing_intervals = 0
            else:
                deltas = ordered.diff().dropna()
                missing_intervals = int(sum(max(int(delta // expected_delta) - 1, 0) for delta in deltas))
            gap_results.append({
                "asset_id": str(asset), "observed_timestamps": int(len(ordered)),
                "estimated_missing_intervals": missing_intervals,
            })
        gap_status = "estimated"
        gap_note = "Fixed-interval estimate only; exchange closures, session breaks, source outages and instrument-specific trading calendars are not modeled."
    else:
        gap_status = "not_assessed"
        gap_note = "No reliable fixed interval mapping exists for this frequency; coverage gaps were not inferred."

    anomaly_results: list[dict[str, Any]] = []
    for asset, group in pd.DataFrame({"asset_id": assets, "timestamp": timestamps, "close": numeric["close"]}).dropna().groupby("asset_id"):
        ordered = group.sort_values("timestamp")
        returns = np.log(ordered["close"]).diff().replace([np.inf, -np.inf], np.nan).dropna()
        if len(returns) < 20:
            anomaly_results.append({"asset_id": str(asset), "observations": int(len(returns)), "flagged_returns": 0, "status": "insufficient_history"})
            continue
        median = float(returns.median())
        mad = float((returns - median).abs().median())
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= 0:
            flagged = pd.Series(False, index=returns.index)
        else:
            flagged = (returns - median).abs() > (8.0 * scale)
        anomaly_results.append({
            "asset_id": str(asset), "observations": int(len(returns)),
            "flagged_returns": int(flagged.sum()), "threshold": "8 robust standard deviations (MAD)",
            "status": "assessed",
        })

    valid_pct = round((int(row_valid.sum()) / total * 100.0), 4) if total else 0.0
    duplicate_rate = round(duplicate_rows / total * 100.0, 4) if total else 0.0
    status = "failed" if invalid_rows or duplicate_rows else ("warning" if any(x.get("estimated_missing_intervals", 0) for x in gap_results) or any(x.get("flagged_returns", 0) for x in anomaly_results) else "passed")
    return {
        "status": status,
        "row_count": total,
        "asset_count": int(assets.dropna().nunique()),
        "valid_rows": int(row_valid.sum()),
        "invalid_rows": invalid_rows,
        "validity_percentage": valid_pct,
        "validity_definition": "Rows passing timestamp/asset, finite numeric, positive OHLC, non-negative volume and OHLC-range checks divided by all rows. Duplicate rows are reported separately.",
        "missing_values_by_column": missing_by_column,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate_percentage": duplicate_rate,
        "ohlc_invalid_rows": int((~ohlc_valid).sum()),
        "non_positive_price_rows": int((~positive_prices).sum()),
        "negative_volume_rows": int((~nonnegative_volume).sum()),
        "time_coverage": {"status": gap_status, "frequency": frequency, "per_asset": gap_results, "note": gap_note},
        "suspicious_price_movements": {
            "method": "Per-asset close-to-close log returns; flag values beyond 8 × 1.4826 × MAD from the median.",
            "per_asset": anomaly_results,
            "note": "Flags are review candidates, not proof of bad data. Genuine market jumps must be retained.",
        },
        "limitations": [
            "Structural checks cannot prove that prices match the true exchange market.",
            "No independent vendor/source comparison is performed.",
            "Expected interval estimates do not apply exchange calendars or session closures.",
            "No rows are deleted, filled, winsorized or rewritten by this report.",
        ],
    }
