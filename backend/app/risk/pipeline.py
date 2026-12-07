from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from backend.app.experiments.cancellation import ExperimentCancelled
from backend.app.risk.expected_shortfall import calculate_es_95
from backend.app.risk.var import calculate_var_95, calculate_var_99


REQUIRED_COLUMNS = (
    "target_timestamp",
    "asset_id",
    "target_return",
    "prediction",
)


class RiskPipelineError(ValueError):
    """Raised when out-of-sample forecasts cannot produce FHS risk points."""


def calculate_fhs_risk_points(
    predictions: pd.DataFrame,
    *,
    assets: list[str] | tuple[str, ...],
    start_timestamp: Any,
    end_timestamp: Any,
    min_observations: int = 100,
    n_simulations: int = 10_000,
    random_state: int = 42,
    cancel_check: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Generate expanding-window FHS VaR/ES forecasts independently per asset.

    Each volatility prediction is aligned to the next-day return through the
    target_timestamp and target_return columns. For a risk forecast at date t,
    only standardized out-of-sample returns strictly before t are used.
    The current day's realized return is added to the residual history only
    after its risk forecast has been generated.

    The date filter controls returned points, not the historical observations
    available to initialize the FHS residual distribution.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas.DataFrame.")
    if predictions.empty:
        raise RiskPipelineError("No out-of-sample predictions were supplied.")
    missing = sorted(set(REQUIRED_COLUMNS) - set(predictions.columns))
    if missing:
        raise RiskPipelineError(
            "Prediction artifact is missing required risk-alignment columns: "
            + ", ".join(missing)
        )
    if not assets:
        raise RiskPipelineError("At least one asset is required.")
    if isinstance(min_observations, bool) or not isinstance(min_observations, int):
        raise TypeError("min_observations must be an integer.")
    if min_observations < 2:
        raise RiskPipelineError("min_observations must be at least 2.")
    if isinstance(n_simulations, bool) or not isinstance(n_simulations, int):
        raise TypeError("n_simulations must be an integer.")
    if n_simulations < 100:
        raise RiskPipelineError("n_simulations must be at least 100.")

    start = _normalize_timestamp(start_timestamp, "start_timestamp")
    end = _normalize_timestamp(end_timestamp, "end_timestamp")
    if start > end:
        raise RiskPipelineError("start_timestamp must not be after end_timestamp.")

    requested_assets = tuple(
        dict.fromkeys(str(asset).strip().upper() for asset in assets)
    )
    if any(not asset for asset in requested_assets):
        raise RiskPipelineError("Asset identifiers must not be empty.")

    frame = predictions.loc[:, list(REQUIRED_COLUMNS)].copy()
    frame["target_timestamp"] = _normalize_timestamp_series(
        frame["target_timestamp"]
    )
    frame["asset_id"] = frame["asset_id"].astype("string").str.strip().str.upper()
    frame["target_return"] = pd.to_numeric(frame["target_return"], errors="coerce")
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")

    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise RiskPipelineError("Risk input contains missing or invalid values.")
    values = frame[["target_return", "prediction"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RiskPipelineError("Risk input contains non-finite numeric values.")
    if (frame["prediction"] <= 0).any():
        raise RiskPipelineError("Volatility forecasts must be strictly positive.")
    if frame.duplicated(["asset_id", "target_timestamp"]).any():
        raise RiskPipelineError(
            "Duplicate asset/target_timestamp forecast rows were found."
        )

    available_assets = set(frame["asset_id"].astype(str))
    missing_assets = sorted(set(requested_assets) - available_assets)
    if missing_assets:
        raise RiskPipelineError(
            "No forecast observations exist for requested asset(s): "
            + ", ".join(missing_assets)
        )

    risk_points: list[dict[str, Any]] = []
    for asset_index, asset_id in enumerate(requested_assets):
        asset_frame = (
            frame.loc[frame["asset_id"] == asset_id]
            .sort_values("target_timestamp", kind="mergesort")
            .reset_index(drop=True)
        )
        # Keep primitive arrays rather than rebuilding and refitting a
        # DataFrame-backed FHS object at every forecast origin.
        standardized_history: list[float] = []
        standardized_history_timestamps: list[pd.Timestamp] = []

        for row_index, row in asset_frame.iterrows():
            if cancel_check is not None and cancel_check():
                raise ExperimentCancelled("Experiment stopped by user during risk evaluation.")

            forecast_timestamp = row["target_timestamp"]
            forecast_volatility = float(row["prediction"])
            actual_return = float(row["target_return"])

            # Only strictly prior OOS residuals are eligible for this forecast.
            if len(standardized_history) >= min_observations:
                standardized_returns = np.asarray(standardized_history, dtype=float)
                rng = np.random.default_rng(
                    random_state + asset_index * 100_003 + row_index
                )
                sampled = rng.choice(
                    standardized_returns,
                    size=n_simulations,
                    replace=True,
                )
                simulated_returns = forecast_volatility * sampled
                var_95 = calculate_var_95(simulated_returns)
                var_99 = calculate_var_99(simulated_returns)
                es_95 = calculate_es_95(simulated_returns)

                if start <= forecast_timestamp <= end:
                    history_timestamps = pd.DatetimeIndex(standardized_history_timestamps)
                    history_gaps_hours = (
                        pd.Series(history_timestamps).diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 3600.0
                    )
                    median_gap_hours = (
                        float(np.median(history_gaps_hours))
                        if len(history_gaps_hours)
                        else None
                    )
                    max_gap_hours = (
                        float(np.max(history_gaps_hours))
                        if len(history_gaps_hours)
                        else None
                    )
                    consecutive_daily = bool(
                        len(history_gaps_hours)
                        and np.all(np.abs(history_gaps_hours - 24.0) <= 6.0)
                    )
                    risk_points.append(
                        {
                            "timestamp": forecast_timestamp,
                            "asset_id": asset_id,
                            "var_95": float(var_95.var),
                            "var_99": float(var_99.var),
                            "es_95": float(es_95.expected_shortfall),
                            "actual_return": actual_return,
                            "forecast_volatility": forecast_volatility,
                            "history_count": len(standardized_history),
                            "history_start_timestamp": str(history_timestamps[0]),
                            "history_end_timestamp": str(history_timestamps[-1]),
                            "history_span_days": float(
                                (history_timestamps[-1] - history_timestamps[0]).total_seconds() / 86_400
                            ),
                            "history_median_gap_hours": median_gap_hours,
                            "history_max_gap_hours": max_gap_hours,
                            "history_sampling_mode": (
                                "consecutive_daily" if consecutive_daily else "sampled_or_irregular"
                            ),
                        }
                    )

            # Append only after today's risk forecast to avoid look-ahead bias.
            standardized_history.append(actual_return / forecast_volatility)
            standardized_history_timestamps.append(forecast_timestamp)

    if not risk_points:
        raise RiskPipelineError(
            "No risk points were produced in the requested date range. "
            f"At least {min_observations} prior out-of-sample observations "
            "per asset are required before the first FHS forecast."
        )

    return risk_points


def _normalize_timestamp(value: Any, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise RiskPipelineError(f"{name} must be a valid timestamp.")
    if timestamp.tzinfo is not None:
        # Preserve exchange-local wall-clock time to match dataset resolver.
        timestamp = timestamp.tz_localize(None)
    return timestamp


def _normalize_timestamp_series(values: pd.Series) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="coerce")
    if timestamps.isna().any():
        raise RiskPipelineError("target_timestamp contains invalid values.")
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_localize(None)
    return timestamps
