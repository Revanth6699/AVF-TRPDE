from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.app.research.integration.dataset_resolver import (
    DatasetResolutionError,
    _normalize_interval,
    _prepare_hourly_research_dataset,
    prepare_research_dataset,
)


def _intraday_frame(days: int = 4) -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2024-01-02", periods=days, freq="B")
    for day_index, day in enumerate(dates):
        base = 100.0 + day_index
        for bar_index, close in enumerate((base, base * 1.01, base * 1.02)):
            rows.append(
                {
                    "timestamp": day + pd.Timedelta(hours=10 + bar_index),
                    "asset_id": "AAPL",
                    "open": close - 0.1,
                    "high": close + 0.2,
                    "low": close - 0.2,
                    "close": close,
                    "volume": 1000.0,
                }
            )
    return pd.DataFrame(rows)


def _daily_frame(days: int = 4) -> pd.DataFrame:
    intraday = _intraday_frame(days)
    intraday["trading_date"] = intraday["timestamp"].dt.normalize()
    return (
        intraday.sort_values("timestamp")
        .groupby(["asset_id", "trading_date"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .rename(columns={"trading_date": "timestamp"})
    )


def test_daily_frequency_maps_to_daily_provider_interval() -> None:
    assert _normalize_interval("daily", {}) == "1day"
    assert _normalize_interval("day", {}) == "1day"
    assert _normalize_interval("1d", {}) == "1day"
    assert _normalize_interval("intraday", {}) == "5min"
    assert _normalize_interval("daily", {"interval": "5min"}) == "1day"
    assert _normalize_interval("intraday", {"intraday_interval": "5m"}) == "5min"


def test_intraday_input_becomes_one_daily_observation_per_asset() -> None:
    intraday = _intraday_frame()
    result = prepare_research_dataset(intraday)

    assert not result.empty
    assert not result.duplicated(["asset_id", "timestamp"]).any()
    assert result["timestamp"].dt.normalize().equals(result["timestamp"])
    assert result["target_timestamp"].gt(result["timestamp"]).all()
    assert np.isfinite(result[["realized_variance", "realized_volatility", "target", "target_return"]]).all().all()

    daily = _daily_frame()
    daily["return"] = np.log(daily["close"]).diff()
    daily["expected_target_return"] = daily["return"].shift(-1)
    expected = daily.dropna(subset=["return", "expected_target_return"])
    np.testing.assert_allclose(
        result["target_return"].to_numpy(dtype=float),
        expected["expected_target_return"].to_numpy(dtype=float),
    )

    # Four source trading days: the first has no lagged daily return and
    # the final has no next-day target, leaving two supervised observations.
    assert len(result) == 2
    assert result["timestamp"].is_monotonic_increasing

    lineage = result.attrs["data_lineage"]
    assert lineage["raw_input_rows"] == len(intraday)
    assert lineage["intraday_bars_used_for_realized_volatility"] == len(intraday)
    assert lineage["daily_ohlcv_rows_before_return_warmup"] == 4
    assert lineage["daily_rows_after_return_warmup"] == 3
    assert lineage["research_rows_after_next_day_target_validation"] == 2
    assert lineage["rows_excluded_during_return_warmup"] == 1
    assert lineage["rows_excluded_for_missing_features_or_next_day_target"] == 1
    assert lineage["intraday_aggregated_to_daily"] is True


def test_daily_input_requires_separate_intraday_observations() -> None:
    with pytest.raises(DatasetResolutionError, match="cannot produce intraday realized variance"):
        prepare_research_dataset(_daily_frame())


def test_missing_intraday_day_does_not_skip_forward_to_a_later_target() -> None:
    daily = _daily_frame()
    intraday = _intraday_frame()
    missing_day = pd.Timestamp("2024-01-04")
    intraday = intraday.loc[intraday["timestamp"].dt.normalize() != missing_day]

    # The full daily calendar is retained during target shifting. Because
    # day 3 has no RV, day 2 cannot silently be labelled with day 4's RV.
    with pytest.raises(DatasetResolutionError, match="no complete next-day target"):
        prepare_research_dataset(daily, intraday_dataframe=intraday)


def _five_minute_frame(hours: int = 48) -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=hours * 12, freq="5min")
    steps = np.arange(len(timestamps), dtype=float)
    close = 40_000.0 * np.exp(0.00005 * steps + 0.0008 * np.sin(steps / 3.0))
    return pd.DataFrame({
        "timestamp": timestamps,
        "asset_id": "BTCUSDT",
        "open": close * 0.9999,
        "high": close * 1.0002,
        "low": close * 0.9998,
        "close": close,
        "volume": np.full(len(close), 2.0),
    })


def test_five_minute_input_builds_next_hour_realized_variance() -> None:
    source = _five_minute_frame()
    result = _prepare_hourly_research_dataset(source, source_frequency="5min")

    assert not result.empty
    assert result.attrs["data_lineage"]["research_frequency"] == "hourly"
    assert result.attrs["data_lineage"]["forecast_horizon"] == "next_hour"
    assert result.attrs["data_lineage"]["realized_variance_method"] == "sum_squared_5min_log_returns"
    assert result["target_timestamp"].sub(result["timestamp"]).eq(pd.Timedelta(hours=1)).all()
    assert result["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 02:00:00")
    assert len(result) == 46  # first hour lacks a leading return; final hour lacks a next-hour target

    source = source.copy()
    source["bar_return"] = np.log(source["close"]).diff()
    source["hour"] = source["timestamp"].dt.floor("h")
    expected_rv = source.loc[source["hour"] == pd.Timestamp("2024-01-01 01:00:00"), "bar_return"].pow(2).sum()
    actual_rv = result.loc[result["timestamp"] == pd.Timestamp("2024-01-01 02:00:00"), "realized_variance"].iloc[0]
    assert actual_rv == pytest.approx(expected_rv)


def test_five_minute_hourly_path_rejects_incomplete_hours() -> None:
    source = _five_minute_frame()
    source = source.loc[source["timestamp"] != pd.Timestamp("2024-01-01 02:25:00")]
    with pytest.raises(DatasetResolutionError, match="missing or irregular 5-minute intervals"):
        _prepare_hourly_research_dataset(source, source_frequency="5min")


def test_native_hourly_input_is_labelled_as_variance_proxy() -> None:
    source = _five_minute_frame()
    hourly = source.groupby(source["timestamp"].dt.floor("h"), as_index=False).agg(
        timestamp=("timestamp", "first"),
        asset_id=("asset_id", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    result = _prepare_hourly_research_dataset(hourly, source_frequency="1h")
    assert result.attrs["data_lineage"]["realized_variance_method"] == "squared_hourly_close_to_close_return_proxy"
    np.testing.assert_allclose(result["realized_variance"], np.square(result["return"]))
