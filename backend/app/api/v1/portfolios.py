from __future__ import annotations

import pandas as pd
from uuid import uuid4
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, status

from backend.app.portfolio.engine import (
    PortfolioExecutionError,
    execute_portfolio,
    periods_per_year_for_frequency,
    interval_seconds_for_frequency,
)
from backend.app.schemas.portfolio import (
    PortfolioComparisonItem,
    PortfolioComparisonResponse,
    PortfolioRequest,
    PortfolioResponse,
)
from backend.app.storage import RecordExistsError, storage


router = APIRouter(prefix="/portfolios", tags=["Portfolios"])


def _normalized_timestamp(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise HTTPException(status_code=422, detail="Date boundaries must be valid timestamps.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _utc_timestamp_string(value) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.isoformat().replace("+00:00", "Z")


def _timestamp_records(frame: pd.DataFrame) -> list[dict]:
    records = frame.to_dict(orient="records")
    for record in records:
        if "timestamp" in record and record["timestamp"] is not None:
            record["timestamp"] = _utc_timestamp_string(record["timestamp"])
    return records


def _validate_request(request: PortfolioRequest) -> tuple[pd.Timestamp, pd.Timestamp, list[str]]:
    start = _normalized_timestamp(request.start_timestamp)
    end = _normalized_timestamp(request.end_timestamp)
    if start > end:
        raise HTTPException(status_code=400, detail="start_timestamp must not be after end_timestamp.")
    assets = [str(asset).strip().upper() for asset in request.assets]
    if any(not asset for asset in assets) or len(set(assets)) != len(assets):
        raise HTTPException(status_code=422, detail="Asset identifiers must be non-empty and unique.")
    if request.strategy not in {"static", "buy_and_hold", "risk_targeted", "mean_variance"}:
        raise HTTPException(
            status_code=422,
            detail="strategy must be one of: static, buy_and_hold, risk_targeted, mean_variance.",
        )
    if request.max_turnover <= 0:
        raise HTTPException(status_code=422, detail="max_turnover must be greater than zero.")
    return start, end, assets


def _comparison_risk_metrics(performance, *, contiguous: bool) -> dict[str, float | None]:
    """Suppress annualized risk metrics when sampled returns are not contiguous."""
    return {
        "volatility": performance.annualized_volatility if contiguous else None,
        "sharpe": performance.sharpe_ratio if contiguous else None,
        "sortino": performance.sortino_ratio if contiguous else None,
    }


def _response(record: dict) -> PortfolioResponse:
    return PortfolioResponse(
        experiment_name=record["experiment_name"],
        dataset_name=record["dataset_name"],
        strategy=record["strategy"],
        model=(record.get("return_series") or [{}])[0].get("forecast_model"),
        positions=record["positions"],
        return_series=record.get("return_series", []),
        performance=record.get("performance", {}),
        observation_count=record["observation_count"],
        asset_count=record["asset_count"],
        status=record["status"],
        run_id=record.get("run_id"),
        created_at=record.get("created_at"),
        configuration=record.get("configuration", {}),
    )


@router.post("", response_model=PortfolioResponse, status_code=status.HTTP_201_CREATED)
def create_portfolio_analysis(request: PortfolioRequest) -> PortfolioResponse:
    """Execute and persist a portfolio using a selected model's OOS forecasts."""
    start, end, assets = _validate_request(request)
    experiment = storage.get_experiment(request.experiment_name)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{request.experiment_name}' was not found.")
    configured_dataset = experiment.get("parameters", {}).get("dataset_name")
    if configured_dataset and configured_dataset != request.dataset_name:
        raise HTTPException(status_code=409, detail="dataset_name does not match the registered experiment configuration.")
    dataset_record = storage.get_dataset(request.dataset_name)
    if dataset_record is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_name}' is not registered.")
    dataset_frequency = str(dataset_record.get("frequency") or "").strip()
    try:
        periods_per_year = periods_per_year_for_frequency(dataset_frequency)
        observation_interval_seconds = interval_seconds_for_frequency(dataset_frequency)
        max_observation_gap_multiple = 3.5 if dataset_frequency.lower() in {"daily", "1d"} else 1.5
    except (PortfolioExecutionError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Registered dataset frequency is missing or unsupported: {dataset_frequency or 'not set'}.",
        ) from exc

    forecast_record = storage.get_forecast(request.experiment_name, request.model)
    if forecast_record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No persisted forecasts exist for model '{request.model}'. Run POST /forecasts first.",
        )
    if forecast_record["dataset_name"] != request.dataset_name:
        raise HTTPException(status_code=409, detail="dataset_name does not match the stored forecast dataset.")

    frame = pd.DataFrame(forecast_record["forecasts"])
    required = {"timestamp", "asset_id", "actual_return", "predicted_volatility"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise HTTPException(
            status_code=409,
            detail="Stored forecast records are missing: " + ", ".join(missing),
        )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].isna().any():
        raise HTTPException(status_code=409, detail="Stored forecast records contain invalid timestamps.")
    if frame["timestamp"].dt.tz is not None:
        frame["timestamp"] = frame["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    frame["asset_id"] = frame["asset_id"].astype(str).str.strip().str.upper()
    frame = frame.loc[
        frame["asset_id"].isin(assets)
        & frame["timestamp"].between(start, end, inclusive="both")
    ].copy()
    if frame.empty:
        raise HTTPException(status_code=409, detail="No forecast observations match the requested assets and date range.")
    observed_assets = set(frame["asset_id"].unique())
    if observed_assets != set(assets):
        raise HTTPException(
            status_code=409,
            detail="Stored forecasts do not cover every requested asset in the selected date range.",
        )

    try:
        execution = execute_portfolio(
            frame,
            strategy=request.strategy,
            volatility_target=request.volatility_target,
            max_position=request.max_position,
            max_turnover=request.max_turnover,
            transaction_cost=request.transaction_cost,
            covariance_window=request.covariance_window,
            risk_aversion=request.risk_aversion,
            periods_per_year=periods_per_year,
            observation_interval_seconds=observation_interval_seconds,
            max_observation_gap_multiple=max_observation_gap_multiple,
        )
    except (PortfolioExecutionError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    run_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    periods_per_year = execution.metrics.get("periods_per_year")
    record = {
        "run_id": run_id,
        "created_at": created_at,
        "configuration": {
            "model": request.model,
            "assets": assets,
            "start_timestamp": _utc_timestamp_string(start),
            "end_timestamp": _utc_timestamp_string(end),
            "volatility_target": request.volatility_target,
            "max_position": request.max_position,
            "max_turnover": request.max_turnover,
            "transaction_cost_rate": request.transaction_cost,
            "covariance_window": request.covariance_window,
            "risk_aversion": request.risk_aversion,
            "periods_per_year": periods_per_year,
            "dataset_frequency": dataset_frequency,
            "observation_interval_seconds": observation_interval_seconds,
            "max_observation_gap_multiple": max_observation_gap_multiple,
            "annualized_return_valid": execution.metrics.get("annualized_return_valid"),
            "sampling_gap_multiple": execution.metrics.get("sampling_gap_multiple"),
        },
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "strategy": request.strategy,
        "positions": _timestamp_records(execution.positions),
        "return_series": _timestamp_records(
            execution.returns.assign(forecast_model=request.model)
        ),
        "performance": execution.metrics,
        "observation_count": execution.observation_count,
        "asset_count": execution.asset_count,
        "status": "completed",
    }
    try:
        storage.save_portfolio_run(record)
    except RecordExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _response(record)


@router.get("", response_model=list[PortfolioResponse])
def list_portfolio_analyses() -> list[PortfolioResponse]:
    """List saved portfolio executions so the workspace can restore after refresh."""
    records = storage.list_portfolios() + storage.list_portfolio_runs()
    records.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return [_response(record) for record in records]


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_portfolio_run(run_id: str) -> None:
    """Delete one immutable portfolio execution."""
    if storage.get_portfolio_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Portfolio run was not found.")
    storage.delete_portfolio_run(run_id)
    return None


@router.delete("/{experiment_name}", status_code=status.HTTP_204_NO_CONTENT)
def delete_legacy_portfolio(experiment_name: str, strategy: str) -> None:
    """Delete a legacy strategy-level portfolio record."""
    if storage.get_portfolio(experiment_name, strategy) is None:
        raise HTTPException(status_code=404, detail="Portfolio analysis was not found.")
    storage.delete_portfolio(experiment_name, strategy)
    return None


@router.get("/runs/{run_id}", response_model=PortfolioResponse)
def get_portfolio_run(run_id: str) -> PortfolioResponse:
    record = storage.get_portfolio_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Portfolio run was not found.")
    return _response(record)


@router.get("/{experiment_name}", response_model=PortfolioResponse)
def get_portfolio_analysis(
    experiment_name: str,
    strategy: str | None = None,
) -> PortfolioResponse:
    if strategy is not None:
        record = storage.get_portfolio(experiment_name, strategy)
        if record is None:
            raise HTTPException(status_code=404, detail="Portfolio analysis was not found.")
        return _response(record)
    records = storage.list_portfolios(experiment_name)
    if not records:
        raise HTTPException(status_code=404, detail="No portfolio analyses were found.")
    if len(records) > 1:
        raise HTTPException(status_code=409, detail="Multiple strategies exist; supply the strategy query parameter.")
    return _response(records[0])


@router.post("/compare", response_model=PortfolioComparisonResponse)
def compare_portfolios(request: PortfolioRequest) -> PortfolioComparisonResponse:
    """Compare persisted portfolio return series on their common dates."""
    _, _, requested_assets = _validate_request(request)
    records = [
        record for record in (storage.list_portfolios(request.experiment_name) + storage.list_portfolio_runs(request.experiment_name))
        if record["dataset_name"] == request.dataset_name
        and {str(position.get("asset_id", "")).strip().upper() for position in record.get("positions", [])}
        == set(requested_assets)
    ]
    if not records:
        raise HTTPException(status_code=404, detail="No completed portfolio analyses were found.")
    # Compare the latest immutable run for each strategy, not every historical version.
    records.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    frames: dict[str, pd.DataFrame] = {}
    frame_configurations: dict[str, dict] = {}
    for record in records:
        strategy = record["strategy"]
        if strategy in frames:
            continue
        series = pd.DataFrame(record.get("return_series", []))
        if series.empty or not {"timestamp", "net_return", "gross_return", "forecast_model"} <= set(series.columns):
            continue
        if series["forecast_model"].nunique() != 1 or str(series["forecast_model"].iloc[0]) != request.model:
            continue
        # Persisted portfolio timestamps are explicit UTC instants. Compare
        # them with UTC-aware boundaries to avoid tz-naive/tz-aware failures.
        series["timestamp"] = pd.to_datetime(series["timestamp"], errors="coerce", utc=True)
        start_utc = pd.to_datetime(request.start_timestamp, errors="coerce", utc=True)
        end_utc = pd.to_datetime(request.end_timestamp, errors="coerce", utc=True)
        series = series.loc[series["timestamp"].between(
            start_utc,
            end_utc,
            inclusive="both",
        )]
        frames[strategy] = series.set_index("timestamp")
        frame_configurations[strategy] = record.get("configuration", {})
    if not frames:
        raise HTTPException(status_code=409, detail="Stored portfolios have no return series in the requested date range.")
    common = set.intersection(*(set(frame.index) for frame in frames.values()))
    if not common:
        raise HTTPException(status_code=409, detail="Stored strategies have no common evaluation dates.")
    common_dates = sorted(common)
    items = []
    for strategy, frame in frames.items():
        aligned = frame.loc[common_dates].sort_index()
        if aligned["forecast_model"].nunique() != 1:
            raise HTTPException(
                status_code=409,
                detail=f"Portfolio '{strategy}' mixes forecast models and cannot be compared as one strategy.",
            )
        returns = aligned["net_return"].astype(float)
        wealth = float((1.0 + returns).prod())
        losses = -returns.to_numpy(dtype=float)
        var95 = float(pd.Series(losses).quantile(0.95))
        var99 = float(pd.Series(losses).quantile(0.99))
        tail = losses[losses >= var95]
        from backend.app.portfolio.portfolio import calculate_performance
        configuration = frame_configurations[strategy]
        periods_per_year = int(configuration.get("periods_per_year") or 252)
        performance = calculate_performance(returns, periods_per_year=periods_per_year)
        interval_seconds = configuration.get("observation_interval_seconds")
        comparison_gaps = aligned.index.to_series().diff().dropna().dt.total_seconds()
        contiguous = (
            interval_seconds is None
            or comparison_gaps.empty
            or bool((comparison_gaps <= float(interval_seconds) * float(configuration.get("max_observation_gap_multiple") or 1.5)).all())
        )
        items.append(
            PortfolioComparisonItem(
                strategy=strategy,
                model=str(aligned["forecast_model"].iloc[0]),
                total_return=performance.total_return if contiguous else None,
                volatility=_comparison_risk_metrics(performance, contiguous=contiguous)["volatility"],
                sharpe=_comparison_risk_metrics(performance, contiguous=contiguous)["sharpe"],
                sortino=_comparison_risk_metrics(performance, contiguous=contiguous)["sortino"],
                max_drawdown=performance.max_drawdown if contiguous else None,
                calmar=performance.calmar_ratio if contiguous else None,
                var_95=var95,
                var_99=var99,
                es_95=float(tail.mean()),
                turnover=float(aligned["turnover"].sum()),
                transaction_costs=float(aligned["transaction_cost"].sum()),
                gross_pnl=float((1.0 + aligned["gross_return"]).prod() - 1.0) if contiguous else None,
                net_pnl=wealth - 1.0 if contiguous else None,
            )
        )
    return PortfolioComparisonResponse(
        experiment_name=request.experiment_name,
        strategies=items,
        observation_count=len(common_dates),
        asset_count=max(record["asset_count"] for record in records),
    )
