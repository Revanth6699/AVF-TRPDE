from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from backend.app.portfolio.portfolio import calculate_performance


class PortfolioExecutionError(ValueError):
    """Raised when a portfolio cannot be constructed from real forecasts."""


@dataclass(frozen=True)
class PortfolioExecution:
    positions: pd.DataFrame
    returns: pd.DataFrame
    metrics: dict[str, float | None]
    asset_count: int
    observation_count: int



def infer_periods_per_year(timestamps: pd.Series | pd.Index) -> int:
    """Infer annualization frequency from the median spacing of portfolio observations.

    Market timestamps are treated as instants; irregular gaps do not dominate
    the estimate because the median positive interval is used.
    """
    values = pd.to_datetime(pd.Series(timestamps), utc=True, errors="coerce").dropna()
    unique = values.drop_duplicates().sort_values()
    if len(unique) < 2:
        raise PortfolioExecutionError(
            "At least two distinct timestamps are required to infer annualization frequency."
        )
    intervals = unique.diff().dropna().dt.total_seconds()
    intervals = intervals[intervals > 0]
    if intervals.empty:
        raise PortfolioExecutionError("Could not infer a positive observation interval.")
    median_seconds = float(intervals.median())
    seconds_per_year = 365.25 * 24.0 * 60.0 * 60.0
    return max(1, int(round(seconds_per_year / median_seconds)))


def interval_seconds_for_frequency(frequency: str) -> float:
    """Convert a registered dataset frequency label into seconds per bar."""
    normalized = str(frequency).strip().lower()
    aliases = {
        "minutely": 60.0,
        "hourly": 3600.0,
        "daily": 86400.0,
        "weekly": 604800.0,
        "monthly": 365.25 * 86400.0 / 12.0,
        "yearly": 365.25 * 86400.0,
    }
    if normalized in aliases:
        return aliases[normalized]
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|min|h|d|w)\s*", normalized)
    if match is None:
        raise PortfolioExecutionError(
            f"Unsupported dataset frequency '{frequency}'. Expected a value such as 1h, 5min, or daily."
        )
    amount = float(match.group(1))
    unit_seconds = {"m": 60.0, "min": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
    interval_seconds = amount * unit_seconds[match.group(2)]
    if not np.isfinite(interval_seconds) or interval_seconds <= 0.0:
        raise PortfolioExecutionError("Dataset frequency must be a positive interval.")
    return interval_seconds


def periods_per_year_for_frequency(frequency: str) -> int:
    """Return annualization periods from registered dataset bar frequency."""
    seconds_per_year = 365.25 * 24.0 * 60.0 * 60.0
    return max(1, int(round(seconds_per_year / interval_seconds_for_frequency(frequency))))


def _forecast_covariance(history: pd.DataFrame, forecast_volatility: np.ndarray) -> np.ndarray:
    """Build a positive-semidefinite covariance forecast from prior returns and current vol forecasts."""
    correlation = history.corr().to_numpy(dtype=float)
    if not np.isfinite(correlation).all():
        raise PortfolioExecutionError("Historical correlation matrix is invalid.")
    correlation = (correlation + correlation.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    correlation = eigenvectors @ np.diag(np.maximum(eigenvalues, 1e-8)) @ eigenvectors.T
    diagonal = np.sqrt(np.maximum(np.diag(correlation), 1e-12))
    correlation = correlation / np.outer(diagonal, diagonal)
    covariance = correlation * np.outer(forecast_volatility, forecast_volatility)
    covariance = (covariance + covariance.T) / 2.0
    if not np.isfinite(covariance).all():
        raise PortfolioExecutionError("Forecast covariance matrix is invalid.")
    return covariance


def _project_capped_simplex(values: np.ndarray, max_position: float) -> np.ndarray:
    """Euclidean projection onto long-only, fully-invested weights with per-asset caps."""
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise PortfolioExecutionError("Optimizer inputs must be a finite vector.")
    if max_position * values.size < 1.0 - 1e-10:
        raise PortfolioExecutionError(
            "max_position is too restrictive for a fully-invested long-only portfolio."
        )
    lower = float(np.min(values - max_position))
    upper = float(np.max(values))
    for _ in range(100):
        threshold = (lower + upper) / 2.0
        projected = np.clip(values - threshold, 0.0, max_position)
        if float(projected.sum()) > 1.0:
            lower = threshold
        else:
            upper = threshold
    weights = np.clip(values - (lower + upper) / 2.0, 0.0, max_position)
    residual = 1.0 - float(weights.sum())
    if abs(residual) > 1e-8:
        eligible = np.flatnonzero(weights < max_position - 1e-10) if residual > 0 else np.flatnonzero(weights > 1e-10)
        if eligible.size:
            weights[eligible] += residual / eligible.size
    if (weights < -1e-8).any() or (weights > max_position + 1e-8).any() or not np.isclose(weights.sum(), 1.0, atol=1e-7):
        raise PortfolioExecutionError("Could not satisfy fully-invested portfolio constraints.")
    return np.clip(weights, 0.0, max_position)


def _mean_variance_weights(
    expected_returns: np.ndarray,
    covariance: np.ndarray,
    *,
    risk_aversion: float,
    max_position: float,
) -> np.ndarray:
    """Maximize mu'w - (risk_aversion / 2) w'Sigma w by projected gradient ascent."""
    if not np.isfinite(risk_aversion) or risk_aversion <= 0.0:
        raise PortfolioExecutionError("risk_aversion must be finite and greater than zero.")
    if covariance.shape != (expected_returns.size, expected_returns.size):
        raise PortfolioExecutionError("Expected-return and covariance dimensions do not match.")
    if not np.isfinite(expected_returns).all() or not np.isfinite(covariance).all():
        raise PortfolioExecutionError("Optimizer estimates must contain only finite values.")
    covariance = (covariance + covariance.T) / 2.0
    largest_eigenvalue = max(float(np.linalg.eigvalsh(covariance).max()), 0.0)
    step_size = 1.0 / max(risk_aversion * largest_eigenvalue, 1e-12)
    weights = _project_capped_simplex(
        np.full(expected_returns.size, 1.0 / expected_returns.size),
        max_position,
    )
    for _ in range(2000):
        gradient = expected_returns - risk_aversion * (covariance @ weights)
        updated = _project_capped_simplex(weights + step_size * gradient, max_position)
        if float(np.max(np.abs(updated - weights))) < 1e-10:
            weights = updated
            break
        weights = updated
    return weights


def execute_portfolio(
    forecasts: pd.DataFrame,
    *,
    strategy: str,
    volatility_target: float,
    max_position: float,
    max_turnover: float,
    transaction_cost: float,
    covariance_window: int = 60,
    min_covariance_observations: int = 20,
    risk_aversion: float = 3.0,
    periods_per_year: int | None = None,
    observation_interval_seconds: float | None = None,
    max_observation_gap_multiple: float = 1.5,
) -> PortfolioExecution:
    """Execute a one-step-ahead portfolio from aligned OOS forecast records."""
    required = {"timestamp", "asset_id", "actual_return", "predicted_volatility"}
    missing = sorted(required - set(forecasts.columns))
    if missing:
        raise PortfolioExecutionError(
            "Forecast records are missing required fields: " + ", ".join(missing)
        )
    if forecasts.empty:
        raise PortfolioExecutionError("No forecast records were supplied.")
    if strategy not in {"static", "buy_and_hold", "risk_targeted", "mean_variance"}:
        raise PortfolioExecutionError(
            "strategy must be one of: static, buy_and_hold, risk_targeted, mean_variance."
        )
    if not np.isfinite([volatility_target, max_position, max_turnover, transaction_cost, risk_aversion]).all():
        raise PortfolioExecutionError("Portfolio parameters must be finite.")
    if volatility_target <= 0 or max_position <= 0 or max_turnover <= 0 or transaction_cost < 0 or risk_aversion <= 0:
        raise PortfolioExecutionError("Portfolio constraints and costs are outside valid ranges.")
    if covariance_window < min_covariance_observations or min_covariance_observations < 2:
        raise PortfolioExecutionError("Covariance window must be at least the minimum history.")

    frame = forecasts.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["asset_id"] = frame["asset_id"].astype(str).str.strip().str.upper()
    frame["actual_return"] = pd.to_numeric(frame["actual_return"], errors="coerce")
    frame["predicted_volatility"] = pd.to_numeric(
        frame["predicted_volatility"], errors="coerce"
    )
    numeric = frame[["actual_return", "predicted_volatility"]].to_numpy(dtype=float)
    if frame[["timestamp", "asset_id"]].isna().any().any() or not np.isfinite(numeric).all():
        raise PortfolioExecutionError("Forecast records contain invalid or non-finite values.")
    if (frame["predicted_volatility"] <= 0).any():
        raise PortfolioExecutionError("Predicted volatility must be strictly positive.")
    if (frame["actual_return"] <= -1).any():
        raise PortfolioExecutionError("Simple asset returns must be greater than -100%.")
    if frame.duplicated(["timestamp", "asset_id"]).any():
        raise PortfolioExecutionError("Duplicate timestamp/asset forecast records exist.")

    assets = sorted(frame["asset_id"].unique().tolist())
    dates = sorted(frame["timestamp"].unique().tolist())
    if periods_per_year is None:
        periods_per_year = infer_periods_per_year(pd.Series(dates))
    if not isinstance(periods_per_year, int) or isinstance(periods_per_year, bool) or periods_per_year <= 0:
        raise PortfolioExecutionError("periods_per_year must be a positive integer.")
    if observation_interval_seconds is not None and (
        not np.isfinite(observation_interval_seconds) or observation_interval_seconds <= 0
    ):
        raise PortfolioExecutionError("observation_interval_seconds must be positive when supplied.")
    if not np.isfinite(max_observation_gap_multiple) or max_observation_gap_multiple < 1.0:
        raise PortfolioExecutionError("max_observation_gap_multiple must be finite and at least 1.0.")
    periodic_volatility_target = volatility_target / np.sqrt(periods_per_year)
    date_deltas = pd.Series(pd.to_datetime(dates, utc=True)).diff().dropna().dt.total_seconds()
    median_observation_gap_seconds = float(date_deltas.median()) if not date_deltas.empty else None
    is_contiguous_return_series = (
        True if observation_interval_seconds is None else
        bool(date_deltas.empty or (date_deltas <= observation_interval_seconds * max_observation_gap_multiple).all())
    )
    # A one-asset Mean Variance run is supported as a degenerate baseline.
    # The fully-invested long-only constraint fixes its allocation at 100%;
    # risk aversion has no allocation effect until multiple assets are available.
    expected = {(date, asset) for date in dates for asset in assets}
    observed = set(zip(frame["timestamp"], frame["asset_id"], strict=True))
    if observed != expected:
        raise PortfolioExecutionError(
            "Forecast panel is incomplete. Every requested asset must have a forecast "
            "and realized return for every portfolio date."
        )
    frame = frame.sort_values(["timestamp", "asset_id"]).reset_index(drop=True)
    returns_matrix = frame.pivot(index="timestamp", columns="asset_id", values="actual_return")
    forecast_matrix = frame.pivot(
        index="timestamp", columns="asset_id", values="predicted_volatility"
    )
    if returns_matrix.isna().any().any() or forecast_matrix.isna().any().any():
        raise PortfolioExecutionError("Forecast panel contains missing asset/date values.")

    count = len(assets)
    base = np.full(count, 1.0 / count, dtype=float)
    current = base.copy()
    previous = np.zeros(count, dtype=float)
    position_rows: list[dict[str, object]] = []
    return_rows: list[dict[str, object]] = []
    historical = returns_matrix.copy()

    for date_index, timestamp in enumerate(dates):
        if strategy == "static":
            proposed = base.copy()
        elif strategy == "buy_and_hold":
            proposed = current.copy()
        elif strategy in {"risk_targeted", "mean_variance"}:
            history = historical.loc[historical.index < timestamp].tail(covariance_window)
            if len(history) < min_covariance_observations:
                # Strictly prior observations only: no look-ahead during warm-up.
                continue
            sigma = forecast_matrix.loc[timestamp, assets].to_numpy(dtype=float)
            covariance = _forecast_covariance(history, sigma)
            if strategy == "risk_targeted":
                estimated_risk = float(np.sqrt(max(base @ covariance @ base, 0.0)))
                if not np.isfinite(estimated_risk) or estimated_risk <= 0:
                    raise PortfolioExecutionError(
                        f"Portfolio risk estimate is not positive at {timestamp}."
                    )
                # Forecast volatility is measured per observation (hourly, 5-minute, etc.),
                # while the user-facing target is annualized. Convert the target to the
                # same observation frequency before calculating the exposure scale.
                # Risk targeting may hold cash, but this engine does not permit leverage.
                exposure_scale = min(periodic_volatility_target / estimated_risk, 1.0)
                proposed = base * exposure_scale
            else:
                expected_returns = history.mean(axis=0).reindex(assets).to_numpy(dtype=float)
                proposed = _mean_variance_weights(
                    expected_returns,
                    covariance,
                    risk_aversion=risk_aversion,
                    max_position=max_position,
                )

        if strategy == "buy_and_hold":
            if np.any(np.abs(proposed) > max_position + 1e-12):
                raise PortfolioExecutionError(
                    f"Buy-and-hold weight drift breaches max_position at {timestamp}; "
                    "the position cap cannot be restored without rebalancing."
                )
        else:
            proposed = np.clip(proposed, -max_position, max_position)
        proposed_turnover = float(np.abs(proposed - previous).sum())
        if strategy == "buy_and_hold" and not position_rows and proposed_turnover > max_turnover:
            # Limit the initial capital deployment; after that no rebalancing occurs.
            proposed = previous + (proposed - previous) * (max_turnover / proposed_turnover)
        elif strategy != "buy_and_hold" and proposed_turnover > max_turnover and proposed_turnover > 0:
            proposed = previous + (proposed - previous) * (max_turnover / proposed_turnover)
        turnover = float(np.abs(proposed - previous).sum())
        day_returns = returns_matrix.loc[timestamp, assets].to_numpy(dtype=float)
        gross_return = float(proposed @ day_returns)
        cost = float(transaction_cost * turnover)
        net_return = gross_return - cost
        if not np.isfinite([gross_return, cost, net_return]).all() or net_return <= -1:
            raise PortfolioExecutionError(
                f"Portfolio return or transaction cost is invalid at {timestamp}."
            )

        for asset, weight in zip(assets, proposed, strict=True):
            position_rows.append(
                {"timestamp": timestamp, "asset_id": asset, "weight": float(weight)}
            )
        return_rows.append(
            {
                "timestamp": timestamp,
                "gross_return": gross_return,
                "net_return": net_return,
                "turnover": turnover,
                "transaction_cost": cost,
                "gross_exposure": float(np.abs(proposed).sum()),
                "net_exposure": float(proposed.sum()),
                # Long-only portfolios keep any unallocated capital in cash.
                # Cash earns zero in this engine and is included in exposure accounting.
                "cash_weight": float(max(0.0, 1.0 - proposed.sum())),
                "predicted_volatility": (
                    float(np.sqrt(max(proposed @ covariance @ proposed, 0.0)))
                    if strategy in {"risk_targeted", "mean_variance"}
                    else None
                ),
                "predicted_annualized_volatility": (
                    float(np.sqrt(max(proposed @ covariance @ proposed, 0.0)) * np.sqrt(periods_per_year))
                    if strategy in {"risk_targeted", "mean_variance"}
                    else None
                ),
            }
        )

        if strategy == "buy_and_hold":
            growth = 1.0 + gross_return
            if growth <= 0:
                raise PortfolioExecutionError("Buy-and-hold portfolio wealth became non-positive.")
            current = proposed * (1.0 + day_returns) / growth
        else:
            current = proposed.copy()
        previous = proposed.copy()

    if not return_rows:
        raise PortfolioExecutionError(
            "No portfolio observations were executable. Risk targeting requires at least "
            f"{min_covariance_observations + 2} aligned dates to initialize and evaluate."
        )
    position_frame = pd.DataFrame(position_rows)
    return_frame = pd.DataFrame(return_rows)
    performance = calculate_performance(
        return_frame["net_return"],
        periods_per_year=periods_per_year,
    )
    # Sparse single-bar returns are not a continuous holding-period return path.
    # Keep sample-based dispersion metrics, but suppress CAGR and Calmar.
    sampled_observation_compound_return = performance.total_return
    sampled_observation_max_drawdown = performance.max_drawdown
    if not is_contiguous_return_series:
        performance = performance.__class__(
            total_return=None,
            annualized_return=None,
            # The stored returns are isolated single-bar samples, not consecutive
            # holding-period returns. Annualized dispersion and ratios would be false.
            annualized_volatility=None,
            sharpe_ratio=None,
            downside_deviation=None,
            sortino_ratio=None,
            max_drawdown=None,
            calmar_ratio=None,
        )
    losses = -return_frame["net_return"].to_numpy(dtype=float)
    var95 = float(np.quantile(losses, 0.95))
    var99 = float(np.quantile(losses, 0.99))
    tail = losses[losses >= var95]
    metrics: dict[str, float | None] = {
        "total_return": performance.total_return,
        "sampled_observation_compound_return": sampled_observation_compound_return,
        "sampled_observation_max_drawdown": sampled_observation_max_drawdown,
        "annualized_return": performance.annualized_return,
        "annualized_volatility": performance.annualized_volatility,
        "sharpe_ratio": performance.sharpe_ratio,
        "downside_deviation": performance.downside_deviation,
        "sortino_ratio": performance.sortino_ratio,
        "max_drawdown": performance.max_drawdown,
        "calmar_ratio": performance.calmar_ratio,
        "var_95": var95,
        "var_99": var99,
        "es_95": float(np.mean(tail)),
        "total_turnover": float(return_frame["turnover"].sum()),
        "total_transaction_cost": float(return_frame["transaction_cost"].sum()),
        "transaction_cost_rate": float(transaction_cost),
        "periods_per_year": float(periods_per_year),
        "annualized_return_valid": float(is_contiguous_return_series),
        "sampled_return_path_only": float(not is_contiguous_return_series),
        "observation_interval_seconds": float(observation_interval_seconds) if observation_interval_seconds is not None else None,
        "median_observation_gap_seconds": median_observation_gap_seconds,
        "max_observation_gap_multiple": float(max_observation_gap_multiple),
        "sampling_gap_multiple": (
            float(median_observation_gap_seconds / observation_interval_seconds)
            if median_observation_gap_seconds is not None and observation_interval_seconds is not None
            else None
        ),
        "volatility_target_annualized": float(volatility_target),
        "volatility_target_per_period": float(periodic_volatility_target),
        "input_date_count": float(len(dates)),
        "warmup_date_count": float(
            len(dates) - len(return_frame)
            if strategy in {"risk_targeted", "mean_variance"}
            else 0
        ),
        "executed_date_count": float(len(return_frame)),
        "mean_forecasted_annualized_volatility": (
            float(return_frame["predicted_annualized_volatility"].mean())
            if strategy in {"risk_targeted", "mean_variance"}
            else None
        ),
        "mean_gross_exposure": float(return_frame["gross_exposure"].mean()),
        "mean_net_exposure": float(return_frame["net_exposure"].mean()),
        "mean_cash_weight": float(return_frame["cash_weight"].mean()),
        "max_cash_weight": float(return_frame["cash_weight"].max()),
        "gross_pnl": (
            float(np.prod(1.0 + return_frame["gross_return"]) - 1.0)
            if is_contiguous_return_series else None
        ),
        "net_pnl": (
            float(np.prod(1.0 + return_frame["net_return"]) - 1.0)
            if is_contiguous_return_series else None
        ),
        "sampled_gross_compound_return": float(np.prod(1.0 + return_frame["gross_return"]) - 1.0),
        "sampled_net_compound_return": float(np.prod(1.0 + return_frame["net_return"]) - 1.0),
    }
    return PortfolioExecution(
        positions=position_frame,
        returns=return_frame,
        metrics=metrics,
        asset_count=count,
        observation_count=len(return_frame),
    )
