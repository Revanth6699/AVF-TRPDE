from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.data.loaders.csv import load_csv
from backend.app.data.loaders.parquet import load_parquet
from backend.app.data.loaders.twelve_data import load_twelve_data
from backend.app.research.volatility.realized import compute_realized_volatility
from backend.app.storage import storage


class DatasetResolutionError(RuntimeError):
    """Raised when a registered dataset cannot be resolved."""


OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")
DAILY_INTERVALS = {"daily": "1day", "day": "1day", "1d": "1day", "1day": "1day"}
INTRADAY_INTERVALS = {"intraday": "5min", "5m": "5min", "5min": "5min"}
INTRADAY_FREQUENCIES = set(INTRADAY_INTERVALS) | {"1min", "15min", "30min", "45min", "1h", "2h", "4h", "8h"}
UPLOAD_DIR = Path(__file__).resolve().parents[4] / "data" / "uploads"


def _parse_datetime(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise DatasetResolutionError(f"Invalid dataset timestamp: {value!r}")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp


def _inclusive_end(value: pd.Timestamp) -> pd.Timestamp:
    """Treat date-only end boundaries as inclusive for the entire exchange-local day."""
    if value.time() == time.min:
        return value + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return value


def _normalize_timestamps(values: pd.Series) -> pd.Series:
    def normalize(value: Any) -> pd.Timestamp:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError):
            return pd.NaT
        if pd.isna(timestamp):
            return pd.NaT
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_localize(None)
        return timestamp

    return values.map(normalize)


def _load_file(path_value: str | Path) -> pd.DataFrame:
    path = Path(str(path_value)).expanduser()
    if not path.exists() or not path.is_file():
        raise DatasetResolutionError(f"Dataset file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_csv(path)
    if suffix in {".parquet", ".pq"}:
        return load_parquet(path)
    raise DatasetResolutionError(
        f"Unsupported dataset file extension '{suffix}'. Use CSV or Parquet."
    )


def _normalize_interval(frequency: str, parameters: dict[str, Any]) -> str:
    normalized = frequency.strip().lower()
    if normalized in DAILY_INTERVALS:
        # Daily source data must remain daily. Intraday sampling is a
        # separate input and is configured with intraday_interval.
        return DAILY_INTERVALS[normalized]
    if normalized in INTRADAY_INTERVALS:
        selected = str(parameters.get("intraday_interval", INTRADAY_INTERVALS[normalized])).lower()
        return INTRADAY_INTERVALS.get(selected, selected)
    selected = str(parameters.get("interval", normalized)).lower()
    return INTRADAY_INTERVALS.get(selected, selected)


def _validate_ohlcv_frame(dataframe: pd.DataFrame, assets: tuple[str, ...]) -> pd.DataFrame:
    required = {"timestamp", "asset_id", *OHLCV_COLUMNS}
    missing = sorted(required.difference(dataframe.columns))
    if missing:
        raise DatasetResolutionError(f"Resolved dataset is missing required OHLCV columns: {missing}")

    result = dataframe.copy()
    result["timestamp"] = _normalize_timestamps(result["timestamp"])
    result["asset_id"] = result["asset_id"].astype("string").str.strip().str.upper()

    for column in OHLCV_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    invalid = result[list(OHLCV_COLUMNS)].isna().any(axis=1)
    invalid |= ~np.isfinite(result[list(OHLCV_COLUMNS)].to_numpy(dtype=float)).all(axis=1)
    invalid |= result["timestamp"].isna() | result["asset_id"].isna() | result["asset_id"].eq("")
    if invalid.any():
        raise DatasetResolutionError(
            f"Resolved OHLCV data contains {int(invalid.sum())} invalid row(s); "
            "invalid observations are not silently dropped."
        )

    rows_before_asset_filter = len(result)
    result = result.loc[result["asset_id"].isin(assets)].copy()
    rows_filtered_by_asset = rows_before_asset_filter - len(result)
    if result.empty:
        raise DatasetResolutionError("No observations remain for the registered assets.")

    duplicate = result.duplicated(["asset_id", "timestamp"], keep=False)
    if duplicate.any():
        raise DatasetResolutionError(
            f"Resolved OHLCV data contains {int(duplicate.sum())} duplicate asset/timestamp rows."
        )

    result = result.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    result.attrs["validation_lineage"] = {
        "input_rows": int(len(dataframe)),
        "rows_filtered_by_registered_asset": int(rows_filtered_by_asset),
        "validated_rows": int(len(result)),
    }
    return result


def _load_raw_dataset(
    dataset: dict[str, Any],
    *,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    source = str(dataset.get("source", "")).strip().lower()
    assets = tuple(
        str(asset).strip().upper()
        for asset in dataset.get("assets", [])
        if str(asset).strip()
    )
    if not assets:
        raise DatasetResolutionError("Registered dataset contains no assets.")

    start = _parse_datetime(dataset["start_timestamp"])
    end = _inclusive_end(_parse_datetime(dataset["end_timestamp"]))
    if start > end:
        raise DatasetResolutionError("Dataset start timestamp is after end timestamp.")

    if source in {"csv", "parquet", "binance_vision"}:
        path_value = parameters.get("path") or parameters.get("data_path") or parameters.get("file_path")
        if not path_value and dataset.get("fingerprint"):
            suffix = ".parquet" if source == "parquet" else ".csv"
            uploaded_path = UPLOAD_DIR / f"{dataset['fingerprint']}{suffix}"
            if uploaded_path.is_file():
                path_value = uploaded_path
            else:
                try:
                    path_value = storage.materialize_dataset_file(str(dataset["fingerprint"]), suffix)
                except Exception:
                    path_value = None
        if not path_value:
            raise DatasetResolutionError(
                f"Dataset source '{source}' requires an uploaded file or parameters.path."
            )
        dataframe = _load_file(path_value)
    elif source in {"twelve_data", "twelvedata", "twelve-data"}:
        interval = _normalize_interval(str(dataset.get("frequency", "daily")), parameters)
        frames = []
        for asset in assets:
            frame = load_twelve_data(
                symbol=asset,
                interval=interval,
                start_date=start.to_pydatetime(),
                end_date=end.to_pydatetime(),
            )
            if frame.empty:
                raise DatasetResolutionError(
                    f"Twelve Data returned no rows for asset '{asset}' at interval '{interval}'."
                )
            frames.append(frame)
        dataframe = pd.concat(frames, ignore_index=True)
    else:
        raise DatasetResolutionError(
            f"Unsupported dataset source '{dataset.get('source')}'. "
            "Supported sources are: twelve_data, csv, parquet, binance_vision."
        )

    result = _validate_ohlcv_frame(dataframe, assets)
    lineage = dict(result.attrs.get("validation_lineage", {}))
    rows_before_date_filter = len(result)
    result = result.loc[(result["timestamp"] >= start) & (result["timestamp"] <= end)].copy()
    lineage["rows_filtered_by_registered_date_range"] = int(rows_before_date_filter - len(result))
    lineage["resolved_ohlcv_rows"] = int(len(result))
    result.attrs["ingestion_lineage"] = lineage
    if result.empty:
        raise DatasetResolutionError(
            "No observations remain after applying the registered dataset date and asset constraints."
        )
    return result.reset_index(drop=True)


def _load_intraday_dataset(
    dataset: dict[str, Any],
    *,
    parameters: dict[str, Any],
) -> pd.DataFrame:
    assets = tuple(str(asset).strip().upper() for asset in dataset.get("assets", []) if str(asset).strip())
    path_value = parameters.get("intraday_path")
    if path_value:
        frame = _load_file(path_value)
    elif str(dataset.get("source", "")).strip().lower() in {"csv", "parquet"}:
        requested_name = parameters.get("intraday_dataset_name")
        candidates = [
            item for item in storage.list_datasets()
            if str(item.get("frequency", "")).strip().lower() in INTRADAY_FREQUENCIES
            and tuple(sorted(str(asset).strip().upper() for asset in item.get("assets", [])))
            == tuple(sorted(assets))
        ]
        if requested_name:
            candidates = [item for item in candidates if item.get("name") == requested_name]
        if len(candidates) != 1:
            if not candidates:
                raise DatasetResolutionError(
                    "Daily CSV/Parquet input requires one registered intraday dataset "
                    "with the same assets. Upload the intraday file or set parameters.intraday_path."
                )
            raise DatasetResolutionError(
                "More than one matching intraday dataset is registered. "
                "Set parameters.intraday_dataset_name to select one."
            )
        intraday_dataset = candidates[0]
        intraday_source = str(intraday_dataset.get("source", "")).strip().lower()
        intraday_suffix = ".parquet" if intraday_source == "parquet" else ".csv"
        intraday_path = UPLOAD_DIR / f"{intraday_dataset.get('fingerprint')}{intraday_suffix}"
        if not intraday_path.is_file():
            try:
                intraday_path = storage.materialize_dataset_file(str(intraday_dataset.get("fingerprint")), intraday_suffix)
            except Exception as exc:
                raise DatasetResolutionError(
                    f"Uploaded intraday file for dataset '{intraday_dataset.get('name')}' could not be retrieved from persistent storage."
                ) from exc
        frame = _load_file(intraday_path)
    elif str(dataset.get("source", "")).strip().lower() in {"twelve_data", "twelvedata", "twelve-data"}:
        if not parameters.get("intraday_start_timestamp"):
            raise DatasetResolutionError(
                "Daily Twelve Data input requires parameters.intraday_start_timestamp "
                "to define the separate intraday realized-volatility history."
            )
        start = _parse_datetime(parameters["intraday_start_timestamp"])
        end = _inclusive_end(_parse_datetime(parameters.get("intraday_end_timestamp", dataset["end_timestamp"])))
        interval = _normalize_interval("intraday", parameters)
        if start > end:
            raise DatasetResolutionError("Intraday start timestamp is after intraday end timestamp.")
        frames = []
        for asset in assets:
            frame = load_twelve_data(
                symbol=asset,
                interval=interval,
                start_date=start.to_pydatetime(),
                end_date=end.to_pydatetime(),
            )
            if frame.empty:
                raise DatasetResolutionError(
                    f"Twelve Data returned no intraday rows for asset '{asset}'."
                )
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
    else:
        raise DatasetResolutionError(
            "Daily OHLCV input needs a separate intraday dataset. "
            "Supply parameters.intraday_path (CSV/Parquet), or use Twelve Data "
            "with parameters.intraday_start_timestamp and parameters.intraday_interval."
        )

    result = _validate_ohlcv_frame(frame, assets)
    lineage = dict(result.attrs.get("validation_lineage", {}))
    start = _parse_datetime(parameters.get("intraday_start_timestamp", dataset["start_timestamp"]))
    end = _inclusive_end(_parse_datetime(parameters.get("intraday_end_timestamp", dataset["end_timestamp"])))
    rows_before_date_filter = len(result)
    result = result.loc[(result["timestamp"] >= start) & (result["timestamp"] <= end)].copy()
    lineage["rows_filtered_by_registered_date_range"] = int(rows_before_date_filter - len(result))
    lineage["resolved_ohlcv_rows"] = int(len(result))
    result.attrs["ingestion_lineage"] = lineage
    if result.empty:
        raise DatasetResolutionError("Intraday dataset has no observations in the configured date range.")
    return result.reset_index(drop=True)


def _daily_ohlcv(intraday: pd.DataFrame) -> pd.DataFrame:
    """Aggregate intraday bars into one exchange-local OHLCV row per asset/day."""
    frame = intraday.copy()
    frame["trading_date"] = frame["timestamp"].dt.normalize()
    daily = (
        frame.sort_values(["asset_id", "timestamp"], kind="mergesort")
        .groupby(["asset_id", "trading_date"], as_index=False, sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
        )
        .rename(columns={"trading_date": "timestamp"})
    )
    return daily[["timestamp", "asset_id", *OHLCV_COLUMNS]]


def _prepare_returns(daily: pd.DataFrame) -> pd.DataFrame:
    result = daily.copy()
    result = result.sort_values(["asset_id", "timestamp"], kind="mergesort")
    result["return"] = result.groupby("asset_id", sort=False)["close"].transform(
        lambda values: np.log(values).diff()
    )
    return result.dropna(subset=["return"]).reset_index(drop=True)


def _merge_realized_volatility(
    daily: pd.DataFrame,
    intraday: pd.DataFrame,
) -> pd.DataFrame:
    try:
        realized = compute_realized_volatility(intraday)
    except (TypeError, ValueError) as exc:
        raise DatasetResolutionError(
            f"Intraday realized-volatility calculation failed: {exc}"
        ) from exc

    if realized.empty:
        raise DatasetResolutionError("Realized-volatility calculation returned no observations.")

    realized = realized.copy()
    realized["trading_date"] = _normalize_timestamps(realized["trading_date"]).dt.normalize()
    result = daily.copy()
    result["trading_date"] = result["timestamp"].dt.normalize()
    merged = result.merge(
        realized[["asset_id", "trading_date", "realized_variance", "realized_volatility", "observation_count"]],
        on=["asset_id", "trading_date"],
        how="left",
        validate="one_to_one",
    )
    return merged.drop(columns=["trading_date"])


def prepare_research_dataset(
    dataframe: pd.DataFrame,
    *,
    intraday_dataframe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build one supervised observation per asset/trading day.

    Intraday bars are used only to calculate that day's realized variance.
    Daily OHLCV features are observed at the close of day t and the target
    is realized volatility on the next available trading day t+1.
    """
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise DatasetResolutionError("Input OHLCV dataset must be a non-empty DataFrame.")

    assets = tuple(sorted(dataframe["asset_id"].astype(str).str.upper().unique()))
    input_lineage = dict(dataframe.attrs.get("ingestion_lineage", {}))
    main = _validate_ohlcv_frame(dataframe, assets)
    main["trading_date"] = main["timestamp"].dt.normalize()
    is_intraday = main.duplicated(["asset_id", "trading_date"], keep=False).any()

    if is_intraday:
        intraday = main
        daily = _daily_ohlcv(intraday)
        intraday_source_rows = len(intraday)
    else:
        daily = main[["timestamp", "asset_id", *OHLCV_COLUMNS]].copy()
        if intraday_dataframe is None:
            raise DatasetResolutionError(
                "Daily OHLCV data cannot produce intraday realized variance. "
                "Provide intraday_dataframe or parameters.intraday_path."
            )
        intraday = _validate_ohlcv_frame(intraday_dataframe, assets)
        intraday_source_rows = len(intraday)

    daily_ohlcv_rows = len(daily)
    daily = daily.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    daily = _prepare_returns(daily)
    daily_return_rows = len(daily)
    if daily.empty:
        raise DatasetResolutionError("Daily return preparation produced no observations.")

    daily = _merge_realized_volatility(daily, intraday)
    daily = daily.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    daily_with_realized_volatility_rows = len(daily)

    # Shift across the complete daily calendar. Missing next-day intraday
    # observations remain missing targets; they are never skipped over.
    grouped = daily.groupby("asset_id", sort=False)
    daily["target"] = grouped["realized_volatility"].shift(-1)
    daily["target_timestamp"] = grouped["timestamp"].shift(-1)
    # The target volatility forecast at t is also the volatility scale
    # for the return realized at target_timestamp (t+1). Retain that
    # next-day return so FHS risk forecasts can be aligned without
    # joining against a truncated supervised dataset.
    daily["target_return"] = grouped["return"].shift(-1)

    numeric_columns = [
        "open", "high", "low", "close", "volume", "return",
        "realized_variance", "realized_volatility", "target", "target_return",
    ]
    result = daily.dropna(subset=numeric_columns + ["target_timestamp"]).copy()
    if result.empty:
        raise DatasetResolutionError(
            "Research preparation produced no complete next-day target observations. "
            "Check the overlap between daily and intraday datasets."
        )

    values = result[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise DatasetResolutionError("Research dataset contains non-finite numeric values.")
    if (result[["realized_variance", "realized_volatility", "target"]] < 0).any().any():
        raise DatasetResolutionError("Realized variance and volatility targets cannot be negative.")

    result = result.sort_values(["timestamp", "asset_id"], kind="mergesort").reset_index(drop=True)
    if result.duplicated(["asset_id", "timestamp"]).any():
        raise DatasetResolutionError("Research dataset must contain one row per asset/trading day.")
    result.attrs["data_lineage"] = {
        **input_lineage,
        "raw_input_rows": int(len(dataframe)),
        "intraday_bars_used_for_realized_volatility": int(intraday_source_rows),
        "daily_ohlcv_rows_before_return_warmup": int(daily_ohlcv_rows),
        "daily_rows_after_return_warmup": int(daily_return_rows),
        "daily_rows_after_realized_volatility_join": int(daily_with_realized_volatility_rows),
        "research_rows_after_next_day_target_validation": int(len(result)),
        "rows_excluded_during_return_warmup": int(daily_ohlcv_rows - daily_return_rows),
        "rows_excluded_for_missing_features_or_next_day_target": int(daily_with_realized_volatility_rows - len(result)),
        "intraday_aggregated_to_daily": bool(is_intraday),
        "aggregation": "one OHLCV observation per asset and UTC calendar day" if is_intraday else "daily OHLCV retained",
    }
    return result


def _prepare_hourly_research_dataset(
    raw: pd.DataFrame,
    *,
    source_frequency: str,
) -> pd.DataFrame:
    """
    Build one supervised observation per UTC hour.

    For 5-minute input, hourly realized variance is the sum of squared
    five-minute close-to-close log returns within each hour. The first
    hour is excluded because its first interval has no prior close in the
    uploaded file. Incomplete subsequent hours are rejected, not imputed.
    For native hourly input, squared hourly close-to-close return is used
    as an explicitly labelled variance proxy, not intrahour realized variance.
    """
    assets = tuple(sorted(raw["asset_id"].astype(str).str.upper().unique()))
    frame = _validate_ohlcv_frame(raw, assets)
    frame = frame.sort_values(["asset_id", "timestamp"], kind="mergesort").copy()
    for asset_id, asset_frame in frame.groupby("asset_id", sort=True):
        gaps = asset_frame["timestamp"].diff().dropna()
        if source_frequency in {"5min", "5m", "intraday"} and not gaps.eq(pd.Timedelta(minutes=5)).all():
            raise DatasetResolutionError(
                f"Five-minute source for asset '{asset_id}' contains missing or irregular 5-minute intervals."
            )
        if source_frequency in {"1h", "hourly", "60min"} and not gaps.eq(pd.Timedelta(hours=1)).all():
            raise DatasetResolutionError(
                f"Hourly source for asset '{asset_id}' contains missing or irregular one-hour intervals."
            )
    frame["hour_timestamp"] = frame["timestamp"].dt.floor("h")
    frame["bar_return"] = frame.groupby("asset_id", sort=False)["close"].transform(
        lambda values: np.log(values).diff()
    )

    if source_frequency in {"5min", "5m", "intraday"}:
        counts = frame.groupby(["asset_id", "hour_timestamp"], sort=True).size()
        # The first hour per asset has one unavailable leading return; omit it.
        first_hours = frame.groupby("asset_id")["hour_timestamp"].min().to_dict()
        invalid_hours = [
            (asset, hour, int(count))
            for (asset, hour), count in counts.items()
            if count != 12 and hour != first_hours.get(asset)
        ]
        if invalid_hours:
            sample = ", ".join(
                f"{asset}@{hour.isoformat()} ({count}/12 bars)"
                for asset, hour, count in invalid_hours[:5]
            )
            raise DatasetResolutionError(
                "Five-minute input contains incomplete UTC hours; hourly RV "
                f"requires 12 bars per hour. Examples: {sample}"
            )

        grouped = frame.groupby(["asset_id", "hour_timestamp"], sort=True)
        hourly = grouped.agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            realized_variance=("bar_return", lambda values: float(np.square(values.dropna()).sum())),
            intraday_return_count=("bar_return", "count"),
            source_bar_count=("close", "size"),
        ).reset_index().rename(columns={"hour_timestamp": "timestamp"})

        # Keep the first bucket temporarily as close-to-close return context.
        # It is excluded from forecast origins after the hourly return feature
        # is calculated; its partial RV is never used as a research target.
        # The first bucket is context only: its first 5-minute return is
        # unavailable without a prior close in the uploaded file. Validate
        # complete OHLCV bars and all 12 returns for every later bucket.
        first_bucket = hourly["timestamp"].eq(
            hourly.groupby("asset_id", sort=False)["timestamp"].transform("min")
        )
        incomplete = (~first_bucket) & (
            hourly["source_bar_count"].ne(12) | hourly["intraday_return_count"].ne(12)
        )
        if incomplete.any():
            raise DatasetResolutionError(
                "Five-minute input has hourly buckets after the initial context bucket "
                "without 12 valid intrabar returns; repair the source history rather "
                "than filling missing observations."
            )
        hourly["realized_volatility"] = np.sqrt(hourly["realized_variance"])
        hourly["realized_variance_method"] = "sum_squared_5min_log_returns"
    elif source_frequency in {"1h", "hourly", "60min"}:
        hourly = frame.rename(columns={"timestamp": "timestamp"}).copy()
        hourly["return"] = hourly.groupby("asset_id", sort=False)["close"].transform(
            lambda values: np.log(values).diff()
        )
        hourly["realized_variance"] = np.square(hourly["return"])
        hourly["realized_volatility"] = hourly["return"].abs()
        hourly["realized_variance_method"] = "squared_hourly_close_to_close_return_proxy"
    else:
        raise DatasetResolutionError(
            f"Hourly research is not implemented for source frequency '{source_frequency}'. "
            "Supported intraday inputs are 5-minute bars and native 1-hour bars."
        )

    hourly = hourly.sort_values(["asset_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    if "return" not in hourly.columns:
        hourly["return"] = hourly.groupby("asset_id", sort=False)["close"].transform(
            lambda values: np.log(values).diff()
        )
    # Timestamp each hourly observation at the hour's close, when all OHLCV
    # and realized-variance inputs for that row are actually observable.
    hourly["timestamp"] = hourly["timestamp"] + pd.Timedelta(hours=1)
    if source_frequency in {"5min", "5m", "intraday"}:
        first_origin_times = {
            asset_id: first_hour + pd.Timedelta(hours=1)
            for asset_id, first_hour in first_hours.items()
        }
        hourly = hourly.loc[
            hourly.apply(
                lambda row: row["timestamp"] != first_origin_times.get(row["asset_id"]),
                axis=1,
            )
        ].copy()
    grouped = hourly.groupby("asset_id", sort=False)
    hourly["target"] = grouped["realized_volatility"].shift(-1)
    hourly["target_timestamp"] = grouped["timestamp"].shift(-1)
    hourly["target_return"] = grouped["return"].shift(-1)

    required = [
        "open", "high", "low", "close", "volume", "return",
        "realized_variance", "realized_volatility", "target", "target_return",
    ]
    result = hourly.dropna(subset=required + ["target_timestamp"]).copy()
    if result.empty:
        raise DatasetResolutionError(
            "Hourly research preparation produced no complete next-hour targets."
        )
    values = result[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (result[["realized_variance", "realized_volatility", "target"]] < 0).any().any():
        raise DatasetResolutionError("Hourly research data contains invalid or negative variance values.")
    result = result.sort_values(["timestamp", "asset_id"], kind="mergesort").reset_index(drop=True)
    if result.duplicated(["asset_id", "timestamp"]).any():
        raise DatasetResolutionError("Hourly research dataset must contain one row per asset/hour.")
    result.attrs["data_lineage"] = {
        **dict(raw.attrs.get("ingestion_lineage", {})),
        "raw_input_rows": int(len(raw)),
        "hourly_ohlcv_rows_before_target_validation": int(len(hourly)),
        "research_rows_after_next_hour_target_validation": int(len(result)),
        "source_frequency": source_frequency,
        "research_frequency": "hourly",
        "forecast_horizon": "next_hour",
        "intraday_aggregated_to_hourly": source_frequency in {"5min", "5m", "intraday"},
        "aggregation": (
            "UTC hourly OHLCV; realized variance=sum of squared 5-minute log returns"
            if source_frequency in {"5min", "5m", "intraday"}
            else "native hourly OHLCV; squared hourly close-to-close return proxy"
        ),
        "realized_variance_method": str(result["realized_variance_method"].iloc[0]),
        "hourly_rows_excluded_for_initial_return_or_next_hour_target": int(len(hourly) - len(result)),
    }
    return result


def resolve_research_dataset(
    dataset: dict[str, Any],
    *,
    parameters: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Resolve data and select a daily or hourly research path from source frequency."""
    if not isinstance(dataset, dict):
        raise TypeError("dataset must be a dictionary.")

    effective_parameters = dict(parameters or {})
    raw = _load_raw_dataset(dataset, parameters=effective_parameters)
    frequency = str(dataset.get("frequency", "daily")).strip().lower()

    if frequency in {"5min", "5m", "intraday"}:
        prepared = _prepare_hourly_research_dataset(raw, source_frequency=frequency)
    elif frequency in {"1h", "hourly", "60min"}:
        prepared = _prepare_hourly_research_dataset(raw, source_frequency=frequency)
    elif frequency in DAILY_INTERVALS:
        intraday = _load_intraday_dataset(dataset, parameters=effective_parameters)
        prepared = prepare_research_dataset(raw, intraday_dataframe=intraday)
    elif frequency in INTRADAY_FREQUENCIES:
        raise DatasetResolutionError(
            f"Source frequency '{frequency}' has no registered research aggregation. "
            "Supported intraday research frequencies are 5min and 1h; daily evaluation remains available."
        )
    else:
        raise DatasetResolutionError(
            f"Unsupported registered dataset frequency '{frequency}'."
        )

    lineage = dict(prepared.attrs.get("data_lineage", {}))
    lineage["registered_source_rows"] = int(dataset.get("row_count", 0) or 0)
    lineage["registered_source_frequency"] = frequency
    prepared.attrs["data_lineage"] = lineage
    return prepared
