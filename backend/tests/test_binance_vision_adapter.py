from __future__ import annotations

import json

import pandas as pd
import pytest

from backend.app.data.binance_vision import (
    BinanceVisionAdapterError,
    parse_binance_vision_klines,
)


def _raw_rows(open_time: int) -> bytes:
    step = 300_000 if open_time < 1e14 else 300_000_000
    rows = [
        [open_time, "100.0", "102.0", "99.0", "101.0", "12.5",
         open_time + step - 1, "1260.0", "42", "6.0", "606.0", "0"],
        [open_time + step, "101.0", "103.0", "100.0", "102.0", "10.0",
         open_time + 2 * step - 1, "1020.0", "38", "5.0", "510.0", "0"],
    ]
    return ("\n".join(",".join(map(str, row)) for row in rows) + "\n").encode()


@pytest.mark.parametrize(
    ("epoch", "expected_unit"),
    [
        (1_767_225_600_000, "ms"),
        (1_767_225_600_000_000, "us"),
    ],
)
def test_binance_adapter_maps_ohlcv_and_detects_epoch_unit(epoch, expected_unit):
    raw = _raw_rows(epoch)
    frame, metadata = parse_binance_vision_klines(raw, "btcusdt")

    assert list(frame.columns) == [
        "timestamp", "asset_id", "open", "high", "low", "close", "volume"
    ]
    assert len(frame) == 2
    assert frame["asset_id"].unique().tolist() == ["BTCUSDT"]
    assert frame["close"].tolist() == [101.0, 102.0]
    assert metadata["timestamp_unit"] == expected_unit
    assert metadata["source_row_count"] == 2
    assert "quote_volume" in metadata["source_extra_fields_retained_in_raw_file"]
    assert raw.startswith(b"1767")


def test_binance_adapter_rejects_unexpected_column_count():
    with pytest.raises(BinanceVisionAdapterError, match="exactly 12"):
        parse_binance_vision_klines(b"1,2,3,4,5,6,7\n", "BTCUSDT")


def test_binance_adapter_rejects_ambiguous_timestamp_units():
    row = b"123456789,1,2,1,2,3,123456999,4,5,1,2,0\n"
    with pytest.raises(BinanceVisionAdapterError, match="Cannot determine timestamp unit"):
        parse_binance_vision_klines(row, "BTCUSDT")


def test_binance_adapter_rejects_invalid_symbol():
    with pytest.raises(BinanceVisionAdapterError, match="valid Binance symbol"):
        parse_binance_vision_klines(_raw_rows(1_767_225_600_000_000), "BTC/USDT")
