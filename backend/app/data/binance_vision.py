from __future__ import annotations

from io import BytesIO
import re
from typing import Any

import numpy as np
import pandas as pd


class BinanceVisionAdapterError(ValueError):
    """Raised when a Binance Vision kline file cannot be parsed safely."""


BINANCE_KLINE_COLUMNS = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "base_volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
)

ADAPTER_VERSION = "1.0.0"


def detect_timestamp_unit(values: pd.Series) -> str:
    """Detect Binance millisecond or microsecond epoch timestamps by magnitude."""
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not (numeric > 0).all():
        raise BinanceVisionAdapterError("Open-time values must be positive numeric epoch timestamps.")

    median = float(numeric.median())
    if 1e12 <= median < 1e14:
        unit = "ms"
    elif 1e15 <= median < 1e17:
        unit = "us"
    else:
        raise BinanceVisionAdapterError(
            "Cannot determine timestamp unit safely. Expected Binance epoch milliseconds "
            "or microseconds; supply a supported Binance Vision kline export."
        )

    converted = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
    if converted.isna().any():
        raise BinanceVisionAdapterError("One or more open-time values are outside the supported timestamp range.")
    return unit


def parse_binance_vision_klines(payload: bytes, symbol: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse the documented 12-column, headerless Binance spot kline CSV.

    The returned frame contains only the canonical OHLCV fields. Callers must
    retain the original payload separately; this function never rewrites it.
    """
    normalized_symbol = str(symbol).strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{2,30}", normalized_symbol):
        raise BinanceVisionAdapterError("A valid Binance symbol is required (for example BTCUSDT).")
    if not payload:
        raise BinanceVisionAdapterError("The Binance Vision file is empty.")

    try:
        source = pd.read_csv(BytesIO(payload), header=None, dtype="string")
    except Exception as exc:
        raise BinanceVisionAdapterError(f"Unable to parse Binance Vision CSV: {exc}") from exc

    if source.empty:
        raise BinanceVisionAdapterError("The Binance Vision file contains no kline rows.")
    if source.shape[1] != len(BINANCE_KLINE_COLUMNS):
        raise BinanceVisionAdapterError(
            f"Expected exactly 12 Binance kline columns; received {source.shape[1]}."
        )

    source.columns = list(BINANCE_KLINE_COLUMNS)
    unit = detect_timestamp_unit(source["open_time"])
    numeric_columns = list(BINANCE_KLINE_COLUMNS)
    numeric = source[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise BinanceVisionAdapterError("Binance kline data contains missing or non-numeric source values.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise BinanceVisionAdapterError("Binance kline data contains non-finite numeric values.")

    timestamps = pd.to_datetime(numeric["open_time"], unit=unit, utc=True, errors="coerce")
    if timestamps.isna().any():
        raise BinanceVisionAdapterError("Binance open-time values could not be converted to UTC.")

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "asset_id": normalized_symbol,
            "open": numeric["open"].astype(float),
            "high": numeric["high"].astype(float),
            "low": numeric["low"].astype(float),
            "close": numeric["close"].astype(float),
            "volume": numeric["base_volume"].astype(float),
        }
    )
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    metadata: dict[str, Any] = {
        "source": "binance_vision_spot_klines",
        "symbol": normalized_symbol,
        "timestamp_unit": unit,
        "source_columns": list(BINANCE_KLINE_COLUMNS),
        "adapter_version": ADAPTER_VERSION,
        "source_row_count": int(len(source)),
        "source_extra_fields_retained_in_raw_file": [
            "close_time",
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
            "ignore",
        ],
    }
    return frame, metadata
