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
        "timestamp": int(timestamps.isna().sum()),
        "asset_id": int((assets.isna() | assets.eq("")).sum()),
        **{
            column: int(pd.to_numeric(frame[column], errors="coerce").isna().sum())
            for column in ("open", "high", "low", "close", "volume")
        },
    }
