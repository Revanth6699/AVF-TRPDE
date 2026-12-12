from __future__ import annotations

import pandas as pd
import pytest

from backend.app.data.multi_asset_universe import (
    MultiAssetUniverseError,
    build_synchronized_hourly_universe,
)


ASSETS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def make_frame() -> pd.DataFrame:
    timestamps = pd.date_range("2025-01-01", periods=5, freq="h", tz="UTC")
    rows = []
    for index, asset in enumerate(ASSETS):
        for step, timestamp in enumerate(timestamps):
            close = 100.0 + index * 10 + step
            rows.append({
                "timestamp": timestamp,
                "asset_id": asset,
                "open": close,
                "high": close + 1,
                "low": close - 1,
                "close": close,
                "volume": 10.0,
            })
    return pd.DataFrame(rows)


def test_accepts_complete_synchronized_multi_asset_hourly_data() -> None:
    result = build_synchronized_hourly_universe(
        make_frame(), symbols=ASSETS, minimum_history_days=0
    )
    assert result.assets == tuple(sorted(ASSETS))
    assert result.rows_per_asset == 5
    assert len(result.dataframe) == 15
    assert str(result.dataframe["timestamp"].dt.tz) == "UTC"
    assert result.dataframe[["timestamp", "asset_id"]].equals(
        result.dataframe[["timestamp", "asset_id"]].sort_values(
            ["timestamp", "asset_id"], kind="mergesort"
        ).reset_index(drop=True)
    )


def test_rejects_missing_asset() -> None:
    frame = make_frame().loc[lambda x: x["asset_id"] != "BNBUSDT"]
    with pytest.raises(MultiAssetUniverseError, match="missing assets"):
        build_synchronized_hourly_universe(frame, symbols=ASSETS, minimum_history_days=0)


def test_rejects_duplicate_asset_timestamp() -> None:
    frame = pd.concat([make_frame(), make_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(MultiAssetUniverseError, match="Duplicate"):
        build_synchronized_hourly_universe(frame, symbols=ASSETS, minimum_history_days=0)


def test_rejects_missing_hour_without_forward_fill() -> None:
    frame = make_frame()
    frame = frame.loc[
        ~((frame["asset_id"] == "ETHUSDT") & (frame["timestamp"] == pd.Timestamp("2025-01-01 02:00", tz="UTC")))
    ]
    with pytest.raises(MultiAssetUniverseError, match="missing hourly bars"):
        build_synchronized_hourly_universe(frame, symbols=ASSETS, minimum_history_days=0)


def test_rejects_naive_timestamps() -> None:
    frame = make_frame()
    frame["timestamp"] = frame["timestamp"].dt.tz_localize(None)
    with pytest.raises(MultiAssetUniverseError, match="timezone-aware UTC"):
        build_synchronized_hourly_universe(frame, symbols=ASSETS, minimum_history_days=0)


def test_enforces_minimum_common_history() -> None:
    with pytest.raises(MultiAssetUniverseError, match="at least 1095 days"):
        build_synchronized_hourly_universe(make_frame(), symbols=ASSETS)
