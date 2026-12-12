from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from backend.app.data.canonical import CANONICAL_COLUMNS, to_canonical


DEFAULT_UNIVERSE = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT")
HOUR = pd.Timedelta(hours=1)


class MultiAssetUniverseError(ValueError):
    """Raised when a synchronized multi-asset universe is not research-ready."""


@dataclass(frozen=True)
class MultiAssetUniverse:
    dataframe: pd.DataFrame
    assets: tuple[str, ...]
    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp
    rows_per_asset: int
    expected_hourly_bars_per_asset: int
    fingerprint_scope: str = "canonical timestamp/asset_id OHLCV"


def build_synchronized_hourly_universe(
    dataframe: pd.DataFrame,
    *,
    symbols: Iterable[str] = DEFAULT_UNIVERSE,
    minimum_history_days: int = 365 * 3,
) -> MultiAssetUniverse:
    """Validate and return a complete, UTC-aligned, 24/7 hourly OHLCV universe.

    Missing hourly bars are reported as errors; this function never forward-fills,
    interpolates, drops, or otherwise repairs market observations.
    """
    expected_assets = tuple(sorted({str(s).strip().upper() for s in symbols}))
    if len(expected_assets) < 2 or any(not s for s in expected_assets):
        raise MultiAssetUniverseError("At least two non-empty asset symbols are required.")
    if minimum_history_days < 0:
        raise MultiAssetUniverseError("minimum_history_days cannot be negative.")
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise MultiAssetUniverseError("Input market data must be a non-empty DataFrame.")

    missing = [column for column in CANONICAL_COLUMNS if column not in dataframe.columns]
    if missing:
        raise MultiAssetUniverseError(f"Missing canonical columns: {', '.join(missing)}")

    frame = dataframe.loc[:, CANONICAL_COLUMNS].copy()
    parsed = pd.to_datetime(frame["timestamp"], errors="coerce")
    if parsed.isna().any():
        raise MultiAssetUniverseError("timestamp contains invalid or missing values.")
    if parsed.dt.tz is None:
        raise MultiAssetUniverseError("All timestamps must be timezone-aware UTC values.")
    frame["timestamp"] = parsed.dt.tz_convert("UTC")
    frame["asset_id"] = frame["asset_id"].astype("string").str.strip().str.upper()
    if frame["asset_id"].isna().any() or frame["asset_id"].eq("").any():
        raise MultiAssetUniverseError("asset_id contains missing or empty values.")

    actual_assets = tuple(sorted(frame["asset_id"].unique().tolist()))
    missing_assets = sorted(set(expected_assets) - set(actual_assets))
    unexpected_assets = sorted(set(actual_assets) - set(expected_assets))
    if missing_assets or unexpected_assets:
        details = []
        if missing_assets:
            details.append(f"missing assets: {', '.join(missing_assets)}")
        if unexpected_assets:
            details.append(f"unexpected assets: {', '.join(unexpected_assets)}")
        raise MultiAssetUniverseError("; ".join(details))

    duplicate = frame.duplicated(["asset_id", "timestamp"], keep=False)
    if duplicate.any():
        raise MultiAssetUniverseError(
            f"Duplicate asset/timestamp observations: {int(duplicate.sum())} rows."
        )

    numeric = ["open", "high", "low", "close", "volume"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    values = frame[numeric].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise MultiAssetUniverseError("OHLCV contains missing, non-numeric, or non-finite values.")
    prices = frame[["open", "high", "low", "close"]]
    invalid = (prices <= 0).any(axis=1)
    invalid |= frame["volume"] < 0
    invalid |= frame["high"] < frame[["open", "close", "low"]].max(axis=1)
    invalid |= frame["low"] > frame[["open", "close"]].min(axis=1)
    if invalid.any():
        raise MultiAssetUniverseError(f"Invalid OHLCV relationships or values in {int(invalid.sum())} rows.")

    frame = frame.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    per_asset = {
        asset: pd.DatetimeIndex(group["timestamp"])
        for asset, group in frame.groupby("asset_id", sort=True)
    }
    reference = per_asset[expected_assets[0]]
    if len(reference) < 2:
        raise MultiAssetUniverseError("At least two hourly observations per asset are required.")

    start = max(index.min() for index in per_asset.values())
    end = min(index.max() for index in per_asset.values())
    if end <= start:
        raise MultiAssetUniverseError("Assets have no overlapping historical period.")

    expected_index = pd.date_range(start=start, end=end, freq=HOUR, tz="UTC")
    if len(expected_index) < 2:
        raise MultiAssetUniverseError("Common history contains fewer than two hourly bars.")

    gap_errors: list[str] = []
    for asset, index in per_asset.items():
        common = index[(index >= start) & (index <= end)]
        missing_times = expected_index.difference(common)
        extra_times = common.difference(expected_index)
        if len(missing_times) or len(extra_times):
            gap_errors.append(
                f"{asset}: {len(missing_times)} missing hourly bars, "
                f"{len(extra_times)} off-hour timestamps"
            )
    if gap_errors:
        raise MultiAssetUniverseError(
            "Hourly synchronization failed (no forward-fill is applied): " + "; ".join(gap_errors)
        )

    history_days = (end - start).total_seconds() / 86400
    if history_days < minimum_history_days:
        raise MultiAssetUniverseError(
            f"Common history is {history_days:.1f} days; at least "
            f"{minimum_history_days} days are required."
        )

    synchronized = frame.loc[
        frame["timestamp"].between(start, end)
    ].copy()
    counts = synchronized.groupby("asset_id").size()
    if len(counts) != len(expected_assets) or counts.nunique() != 1:
        raise MultiAssetUniverseError("Assets do not have equal observation counts over common history.")

    synchronized = synchronized.sort_values(
        ["timestamp", "asset_id"], kind="mergesort"
    ).reset_index(drop=True)
    # Re-run the established canonical contract after the universe-specific checks.
    synchronized = to_canonical(synchronized, validate=True)
    return MultiAssetUniverse(
        dataframe=synchronized,
        assets=expected_assets,
        start_timestamp=start,
        end_timestamp=end,
        rows_per_asset=int(counts.iloc[0]),
        expected_hourly_bars_per_asset=len(expected_index),
    )
