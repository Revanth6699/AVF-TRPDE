from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from backend.app.experiments.cancellation import (
    ExperimentCancelled,
    begin_experiment,
    finish_experiment,
    get_cancel_check,
    has_active_worker,
    request_experiment_cancel,
)

from backend.app.experiments.artifacts import (
    ExperimentArtifactError,
    load_experiment_results,
    save_experiment_artifacts,
)
from backend.app.experiments.configuration import (
    parse_experiment_config,
)
from backend.app.experiments.runner import run_experiments
from backend.app.research.integration.dataset_resolver import (
    DatasetResolutionError,
    resolve_research_dataset,
)
from backend.app.research.evaluation.walk_forward_evaluation import (
    evaluate_walk_forward_predictions,
)
from backend.app.risk.pipeline import calculate_fhs_risk_points
from backend.app.risk.kupiec import kupiec_unconditional_coverage
from backend.app.risk.christoffersen import christoffersen_test
from backend.app.research.regimes.hmm import HMMConfig
from backend.app.research.models.xgboost import XGBoostConfig
from backend.app.research.walk_forward.runner import (
    WalkForwardRunner,
)
from backend.app.research.walk_forward.splitter import (
    WalkForwardSplitter,
)
from backend.app.schemas.experiment import (
    ExperimentListResponse,
    ExperimentRequest,
    ExperimentResponse,
    ExperimentRunRequest,
    ExperimentRunResponse,
    ExperimentRunResultResponse,
)
from backend.app.storage import (
    RecordExistsError,
    storage,
)


router = APIRouter(
    prefix="/experiments",
    tags=["Experiments"],
)


SUPPORTED_RESEARCH_MODELS = (
    "EWMA",
    "GJR-GARCH",
    "XGBoost",
    "Regime-XGBoost",
)

DEFAULT_FEATURE_COLUMNS = (
    "return",
    "realized_volatility",
    "open",
    "high",
    "low",
    "close",
    "volume",
)


def _model_dump(model: Any) -> dict[str, Any]:
    """Serialize a Pydantic model."""

    if hasattr(model, "model_dump"):
        return model.model_dump()

    return model.dict()


def _build_experiment_response(
    request: ExperimentRequest,
    *,
    status_value: str = "configured",
) -> ExperimentResponse:
    """Build the API representation of an experiment."""

    return ExperimentResponse(
        name=request.name,
        description=request.description,
        models=request.models,
        metrics=request.metrics,
        risk_measures=request.risk_measures,
        parameters=request.parameters,
        metadata=request.metadata,
        status=status_value,
    )


def _registered_experiment_config(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Convert a stored experiment record into research configuration."""

    return {
        "experiments": [
            {
                "name": record["name"],
                "description": record["description"],
                "models": record["models"],
                "metrics": record["metrics"],
                "risk_measures": record["risk_measures"],
                "parameters": record["parameters"],
                "metadata": record["metadata"],
            }
        ]
    }


def _parameter_int(
    parameters: dict[str, Any],
    key: str,
    default: int,
) -> int:
    value = parameters.get(key, default)

    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Parameter '{key}' must be an integer."
        ) from exc

    if normalized < 1:
        raise ValueError(
            f"Parameter '{key}' must be greater than zero."
        )

    return normalized


def _parameter_float(
    parameters: dict[str, Any],
    key: str,
    default: float,
) -> float:
    value = parameters.get(key, default)

    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Parameter '{key}' must be numeric."
        ) from exc

    return normalized


def _resolve_registered_dataset(
    record: dict[str, Any],
    parameters: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """
    Resolve the dataset associated with an experiment.

    Preferred configuration:
        parameters.dataset_name

    For the existing single-dataset API test, a unique registered
    dataset whose asset matches the experiment metadata is accepted.
    """

    requested_name = parameters.get("dataset_name")

    if requested_name:
        dataset = storage.get_dataset(
            str(requested_name)
        )

        if dataset is None:
            raise DatasetResolutionError(
                f"Dataset '{requested_name}' was not found."
            )

        return str(requested_name), dataset

    datasets = storage.list_datasets()

    if not datasets:
        raise DatasetResolutionError(
            "No registered datasets are available."
        )

    experiment_asset = str(
        record.get("metadata", {}).get("asset", "")
    ).strip().upper()

    matching = []

    for dataset in datasets:
        assets = tuple(
            str(asset).strip().upper()
            for asset in dataset.get("assets", [])
        )

        if experiment_asset and experiment_asset in assets:
            matching.append(dataset)

    if len(matching) == 1:
        dataset = matching[0]
        return str(dataset["name"]), dataset

    if len(datasets) == 1:
        dataset = datasets[0]
        return str(dataset["name"]), dataset

    raise DatasetResolutionError(
        "Experiment does not specify parameters.dataset_name "
        "and the registered datasets cannot be resolved "
        "unambiguously."
    )


def _build_research_runner(
    parameters: dict[str, Any],
    *,
    observation_count: int | None = None,
) -> WalkForwardRunner:
    """Build a bounded-cost chronological walk-forward runner.

    Large datasets use a deterministic evaluation stride instead of
    fitting every model once per observation. Explicit step_size overrides
    the automatic stride; max_walk_forward_folds controls its default budget.
    """

    observation_count = max(0, int(observation_count or 0))
    default_train_size = (
        min(2_000, max(120, observation_count // 10))
        if observation_count
        else 120
    )
    train_size = _parameter_int(parameters, "train_size", default_train_size)
    test_size = _parameter_int(parameters, "test_size", 1)

    if "step_size" in parameters:
        step_size = _parameter_int(parameters, "step_size", 1)
    else:
        max_folds = _parameter_int(parameters, "max_walk_forward_folds", 1_000)
        if max_folds < 1 or max_folds > 10_000:
            raise ValueError("max_walk_forward_folds must be between 1 and 10000.")
        available_origins = max(0, observation_count - train_size - test_size)
        step_size = max(1, math.ceil(available_origins / max_folds))

    expanding = bool(parameters.get("expanding", False))
    splitter = WalkForwardSplitter(
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        expanding=expanding,
    )
    return WalkForwardRunner(splitter)


def _build_model_parameters(
    parameters: dict[str, Any],
) -> dict[str, Any]:
    """Build explicit parameters for the locked models."""

    ewma_decay = _parameter_float(
        parameters,
        "ewma_decay",
        0.94,
    )

    hmm_components = _parameter_int(
        parameters,
        "hmm_n_components",
        3,
    )

    hmm_config = HMMConfig(
        n_components=hmm_components,
        covariance_type=str(
            parameters.get(
                "hmm_covariance_type",
                "full",
            )
        ),
        n_iter=_parameter_int(
            parameters,
            "hmm_n_iter",
            100,
        ),
        tol=_parameter_float(
            parameters,
            "hmm_tol",
            1e-4,
        ),
        random_state=_parameter_int(
            parameters,
            "hmm_random_state",
            42,
        ),
        min_covar=_parameter_float(
            parameters,
            "hmm_min_covar",
            1e-6,
        ),
    )

    xgboost_config = XGBoostConfig(
        n_estimators=_parameter_int(
            parameters,
            "xgb_n_estimators",
            60,
        ),
        max_depth=_parameter_int(
            parameters,
            "xgb_max_depth",
            4,
        ),
        learning_rate=_parameter_float(
            parameters,
            "xgb_learning_rate",
            0.3,
        ),
        subsample=_parameter_float(
            parameters,
            "xgb_subsample",
            1.0,
        ),
        colsample_bytree=_parameter_float(
            parameters,
            "xgb_colsample_bytree",
            1.0,
        ),
        min_child_weight=_parameter_float(
            parameters,
            "xgb_min_child_weight",
            1.0,
        ),
        reg_alpha=_parameter_float(
            parameters,
            "xgb_reg_alpha",
            0.0,
        ),
        reg_lambda=_parameter_float(
            parameters,
            "xgb_reg_lambda",
            1.0,
        ),
        random_state=_parameter_int(
            parameters,
            "xgb_random_state",
            42,
        ),
        objective=str(
            parameters.get(
                "xgb_objective",
                "reg:squarederror",
            )
        ),
    )

    return {
        "ewma_decay": ewma_decay,
        "hmm_config": hmm_config,
        "xgboost_config": xgboost_config,
    }


def _feature_columns(
    parameters: dict[str, Any],
) -> tuple[str, ...]:
    configured = parameters.get(
        "feature_columns"
    )

    if configured is None:
        return DEFAULT_FEATURE_COLUMNS

    if not isinstance(configured, (list, tuple)):
        raise ValueError(
            "Parameter 'feature_columns' must be a list or tuple."
        )

    columns = tuple(
        str(column).strip()
        for column in configured
        if str(column).strip()
    )

    if not columns:
        raise ValueError(
            "Parameter 'feature_columns' must not be empty."
        )

    return columns


def _execute_research(
    experiment: Any,
    record: dict[str, Any],
    cancel_check,
) -> dict[str, Any]:
    """
    Execute the real AVF-TRPDE walk-forward research pipeline.

    The execution boundary is:

        registered experiment
            -> registered dataset
            -> research-ready dataframe
            -> walk-forward runner
            -> model predictions
            -> experiment artifacts
    """

    if cancel_check():
        raise ExperimentCancelled("Experiment stopped by user.")

    parameters = dict(
        experiment.parameters or {}
    )

    metadata = dict(
        experiment.metadata or {}
    )

    dataset_name, dataset = (
        _resolve_registered_dataset(
            record,
            parameters,
        )
    )

    research_dataframe = (
        resolve_research_dataset(
            dataset,
            parameters=parameters,
        )
    )

    runner = _build_research_runner(
        parameters,
        observation_count=int(research_dataframe["timestamp"].nunique()),
    )

    model_parameters = _build_model_parameters(
        parameters
    )

    feature_columns = _feature_columns(
        parameters
    )

    requested_models = tuple(
        experiment.models
    )

    predictions: list[Any] = []
    model_results: dict[str, Any] = {}

    requested_ablations = parameters.get("ablations")
    if requested_ablations is not None:
        if not isinstance(requested_ablations, (list, tuple)) or not requested_ablations:
            raise ValueError(
                "Parameter 'ablations' must be a non-empty list containing "
                "one or more of A0, A1, A2, and A3."
            )

        ablation_names = tuple(str(name).strip().upper() for name in requested_ablations)
        supported_ablations = {"A0", "A1", "A2", "A3"}
        unsupported_ablations = sorted(set(ablation_names) - supported_ablations)
        if unsupported_ablations:
            raise ValueError(
                "Unsupported ablation names: " + ", ".join(unsupported_ablations)
            )
        if len(set(ablation_names)) != len(ablation_names):
            raise ValueError("Parameter 'ablations' must not contain duplicates.")

        for ablation_name in ablation_names:
            ablation_result = runner.run_ablation(
                research_dataframe,
                ablation=ablation_name,
                target_column="target",
                hmm_config=model_parameters["hmm_config"],
                xgboost_config=model_parameters["xgboost_config"],
                feature_columns=feature_columns,
                cancel_check=cancel_check,
            )
            ablation_predictions = ablation_result.predictions.copy()
            ablation_predictions["model"] = ablation_name
            predictions.append(ablation_predictions)
            model_results[ablation_name] = {
                "description": ablation_result.description,
                "fold_count": ablation_result.fold_count,
                "prediction_count": ablation_result.prediction_count,
            }
    else:
        for model in requested_models:
            if model == "HMM":
                continue

            if model not in SUPPORTED_RESEARCH_MODELS:
                raise ValueError(
                    f"Unsupported research model: {model}"
                )

            result = runner.run_model(
                research_dataframe,
                model=model,
                target_column="target",
                ewma_decay=model_parameters["ewma_decay"],
                hmm_config=model_parameters["hmm_config"],
                xgboost_config=model_parameters["xgboost_config"],
                feature_columns=feature_columns,
                cancel_check=cancel_check,
            )

            model_predictions = result.predictions.copy()
            model_predictions["model"] = model
            predictions.append(model_predictions)
            model_results[model] = {
                "fold_count": result.fold_count,
                "prediction_count": result.prediction_count,
            }

    if not predictions:
        raise ValueError(
            "No executable forecasting models or ablations were "
            "requested by the experiment."
        )

    import pandas as pd

    if cancel_check():
        raise ExperimentCancelled("Experiment stopped by user.")

    combined_predictions = pd.concat(
        predictions,
        ignore_index=True,
    )

    combined_predictions = (
        combined_predictions
        .sort_values(
            [
                "timestamp",
                "asset_id",
                "model",
            ]
        )
        .reset_index(drop=True)
    )

    # Each model forecast is generated at t for next-day realized
    # volatility at t+1. Attach the matching t+1 return from the
    # same research calendar for downstream FHS risk analysis.
    target_alignment = research_dataframe.loc[
        :,
        ["timestamp", "asset_id", "target_timestamp", "target_return"],
    ]
    combined_predictions = combined_predictions.merge(
        target_alignment,
        on=["timestamp", "asset_id"],
        how="left",
        validate="many_to_one",
    )
    if combined_predictions[["target_timestamp", "target_return"]].isna().any().any():
        raise ValueError(
            "Forecast output could not be aligned to the next-day return calendar."
        )

    evaluation = evaluate_walk_forward_predictions(
        combined_predictions,
        metrics=tuple(experiment.metrics),
        n_bootstrap=_parameter_int(
            parameters,
            "bootstrap_samples",
            2_000,
        ),
        confidence_level=_parameter_float(
            parameters,
            "confidence_level",
            0.95,
        ),
        random_state=_parameter_int(
            parameters,
            "bootstrap_random_state",
            42,
        ),
    )

    risk_analysis: dict[str, Any] = {
        "status": "not_requested",
        "models": {},
    }
    requested_risk = {str(item).strip().upper() for item in experiment.risk_measures}
    supported_risk = {"VAR95", "VAR99", "ES95"}
    unsupported_risk = sorted(requested_risk - supported_risk)
    if unsupported_risk:
        raise ValueError("Unsupported risk measures: " + ", ".join(unsupported_risk))

    if requested_risk:
        risk_analysis["status"] = "completed"
        min_risk_observations = _parameter_int(parameters, "risk_min_observations", 250)
        risk_simulations = _parameter_int(parameters, "risk_simulations", 20_000)
        if risk_simulations < 100 or risk_simulations > 100_000:
            raise ValueError("risk_simulations must be between 100 and 100000.")
        risk_seed = _parameter_int(parameters, "risk_random_state", 42)
        for model_index, model in enumerate(model_results):
            model_frame = combined_predictions.loc[
                combined_predictions["model"].astype(str) == str(model)
            ].copy()
            risk_input = model_frame.loc[
                :, ["target_timestamp", "asset_id", "target_return", "prediction"]
            ]
            if risk_input.empty:
                raise ValueError(f"No aligned forecast rows available for risk model '{model}'.")
            risk_points = calculate_fhs_risk_points(
                risk_input,
                assets=sorted(risk_input["asset_id"].astype(str).str.upper().unique().tolist()),
                start_timestamp=risk_input["target_timestamp"].min(),
                end_timestamp=risk_input["target_timestamp"].max(),
                min_observations=min_risk_observations,
                n_simulations=risk_simulations,
                random_state=risk_seed + model_index * 1009,
                cancel_check=cancel_check,
            )
            storage.upsert_risk({
                "experiment_name": experiment.name,
                "dataset_name": dataset_name,
                "model": str(model),
                "risk_points": risk_points,
                "observation_count": len(risk_points),
                "asset_count": len({point["asset_id"] for point in risk_points}),
                "status": "completed",
            })
            model_backtests = []
            risk_frame = pd.DataFrame(risk_points)
            for asset_id, asset_frame in risk_frame.groupby("asset_id", sort=True):
                if len(asset_frame) < 2:
                    continue
                actual_returns = asset_frame["actual_return"].to_numpy(dtype=float)
                for confidence_level, column in ((0.95, "var_95"), (0.99, "var_99")):
                    var_losses = asset_frame[column].to_numpy(dtype=float)
                    kupiec = kupiec_unconditional_coverage(actual_returns, var_losses, confidence_level)
                    christoffersen = christoffersen_test(actual_returns, var_losses, confidence_level)
                    model_backtests.append({
                        "asset_id": str(asset_id),
                        "measure": f"VaR{int(confidence_level * 100)}",
                        "observations": kupiec.observation_count,
                        "violations": kupiec.exception_count,
                        "violation_rate": kupiec.observed_exception_rate,
                        "kupiec_lr": kupiec.lr_statistic,
                        "kupiec_p_value": kupiec.p_value,
                        "christoffersen_independence_lr": christoffersen.lr_independence,
                        "christoffersen_independence_p_value": christoffersen.independence_p_value,
                        "christoffersen_conditional_coverage_lr": christoffersen.lr_conditional_coverage,
                        "christoffersen_conditional_coverage_p_value": christoffersen.conditional_coverage_p_value,
                    })
            risk_analysis["models"][str(model)] = {
                "status": "completed",
                "risk_points": len(risk_points),
                "asset_count": len({point["asset_id"] for point in risk_points}),
                "mean_var_95": float(risk_frame["var_95"].mean()),
                "mean_var_99": float(risk_frame["var_99"].mean()),
                "mean_es_95": float(risk_frame["es_95"].mean()),
                "backtests": model_backtests,
                "backtest_warning": (
                    "Backtest sample is limited to sampled out-of-sample walk-forward origins; "
                    "interpret 99% VaR tests cautiously when expected exceptions are low."
                ),
            }

    artifact_metadata = {
        "experiment_name": experiment.name,
        "dataset_name": dataset_name,
        "models_requested": list(
            requested_models
        ),
        "models_executed": list(
            model_results.keys()
        ),
        "risk_measures_requested": list(experiment.risk_measures),
        "risk_analysis": risk_analysis,
        "ablations_requested": (
            list(ablation_names)
            if requested_ablations is not None
            else []
        ),
        "research_rows": len(
            research_dataframe
        ),
        "prediction_rows": len(
            combined_predictions
        ),
        "feature_columns": list(
            feature_columns
        ),
        "parameters": parameters,
        "metadata": metadata,
        "model_results": model_results,
        "evaluation": evaluation,
        "status": "completed",
    }

    if cancel_check():
        raise ExperimentCancelled("Experiment stopped by user.")

    artifacts = save_experiment_artifacts(
        experiment.name,
        artifact_metadata,
        combined_predictions,
    )

    return {
        "status": "completed",
        "dataset_name": dataset_name,
        "research_rows": len(
            research_dataframe
        ),
        "prediction_rows": len(
            combined_predictions
        ),
        "models_requested": list(
            requested_models
        ),
        "models_executed": list(
            model_results.keys()
        ),
        "risk_measures_requested": list(experiment.risk_measures),
        "risk_analysis": risk_analysis,
        "ablations_executed": (
            list(ablation_names)
            if requested_ablations is not None
            else []
        ),
        "model_results": model_results,
        "evaluation": evaluation,
        "artifacts": {
            name: {
                "path": str(
                    artifact.path
                ),
                "artifact_type": (
                    artifact.artifact_type
                ),
                "size_bytes": (
                    artifact.size_bytes
                ),
            }
            for name, artifact in artifacts.items()
        },
    }


@router.post(
    "",
    response_model=ExperimentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_experiment(
    request: ExperimentRequest,
) -> ExperimentResponse:
    """
    Validate and persist an experiment configuration.
    """

    raw_config = {
        "experiments": [
            _model_dump(request),
        ],
    }

    try:
        parse_experiment_config(
            raw_config
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    response = _build_experiment_response(
        request
    )

    try:
        storage.save_experiment(
            _model_dump(response)
        )
    except RecordExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return response


def _reconcile_stale_cancellation(record: dict[str, Any]) -> dict[str, Any]:
    """Reconcile persisted execution states whose in-process worker is gone.

    Worker ownership is process-local. After a Render restart or deploy, a
    persisted running/cancelling record can outlive its worker. Reconcile it
    on reads so the UI never presents a phantom active execution.
    """
    name = str(record.get("name", ""))
    current_status = record.get("status")
    if (
        current_status in {"running", "cancelling"}
        and name
        and not has_active_worker(name)
    ):
        message = (
            "Cancellation finalized because the worker is no longer active."
            if current_status == "cancelling"
            else (
                "Execution marked cancelled because the previous worker is no "
                "longer active. No execution results were produced."
            )
        )
        storage.update_experiment_execution(
            name,
            "cancelled",
            {"message": message},
        )
        refreshed = storage.get_experiment(name)
        if refreshed is not None:
            return refreshed
    return record


@router.get(
    "",
    response_model=ExperimentListResponse,
)
def list_experiments() -> ExperimentListResponse:
    """Return all persistently registered experiments."""

    records = [
        _reconcile_stale_cancellation(record)
        for record in storage.list_experiments()
    ]

    experiments = [
        ExperimentResponse(
            name=record["name"],
            description=record["description"],
            models=record["models"],
            metrics=record["metrics"],
            risk_measures=record[
                "risk_measures"
            ],
            parameters=record[
                "parameters"
            ],
            metadata=record[
                "metadata"
            ],
            status=record["status"],
            execution_result=record.get("execution_result", {}),
        )
        for record in records
    ]

    return ExperimentListResponse(
        experiments=experiments,
        count=len(experiments),
    )


def _run_registered_experiment_background(experiment_name: str) -> None:
    """Execute a previously accepted experiment outside the HTTP request."""
    try:
        record = storage.get_experiment(experiment_name)
        if record is None:
            return
        cancel_check = get_cancel_check(experiment_name)
        configuration = parse_experiment_config(_registered_experiment_config(record))
        handlers = {
            experiment.name: (
                lambda current,
                current_record=record,
                current_cancel_check=cancel_check:
                _execute_research(current, current_record, current_cancel_check)
            )
            for experiment in configuration.experiments
        }
        summary = run_experiments(configuration, handlers=handlers)
        for item in summary.results:
            next_status = (
                "completed" if item.status == "success"
                else "cancelled" if item.status == "cancelled"
                else "failed"
            )
            payload = item.result if isinstance(item.result, dict) else {"error": item.error or "Execution failed."}
            storage.update_experiment_execution(item.name, next_status, payload)
    except Exception as exc:
        storage.update_experiment_execution(experiment_name, "failed", {"error": str(exc)})
    finally:
        finish_experiment(experiment_name)


@router.post(
    "/run",
    response_model=ExperimentRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def run_experiment(
    request: ExperimentRunRequest,
    background_tasks: BackgroundTasks,
) -> ExperimentRunResponse:
    """Accept experiment jobs immediately; workers persist final status and results."""
    names = list(dict.fromkeys(request.experiment_names))
    if not names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one experiment name is required.",
        )

    for name in names:
        if storage.get_experiment(name) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Experiment '{name}' was not found.",
            )

    started: list[str] = []
    for name in names:
        if not begin_experiment(name):
            for started_name in started:
                finish_experiment(started_name)
                storage.update_experiment_execution(
                    started_name, "configured",
                    {"message": "Batch start rolled back because another experiment was already running."},
                )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Experiment '{name}' is already running.",
            )
        started.append(name)

    for name in names:
        storage.update_experiment_execution(
            name, "running",
            {"message": "Accepted by the API; research worker is running."},
        )
        background_tasks.add_task(_run_registered_experiment_background, name)

    return ExperimentRunResponse(
        experiment_count=len(names),
        successful_count=0,
        failed_count=0,
        all_successful=False,
        results=[
            ExperimentRunResultResponse(
                name=name,
                status="running",
                result={"message": "Accepted. Refresh the experiment list for live status and completed results."},
                error=None,
            )
            for name in names
        ],
    )


@router.post(
    "/{experiment_name}/cancel",
    response_model=ExperimentResponse,
)
def cancel_experiment(experiment_name: str) -> ExperimentResponse:
    """Request cooperative cancellation of a running experiment."""
    record = storage.get_experiment(experiment_name)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    record = _reconcile_stale_cancellation(record)

    if record.get("status") != "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Experiment is not running (current status: {record.get('status')}).",
        )

    # If the worker disappeared after a process restart, this also clears
    # the persisted stale running state instead of leaving it stuck forever.
    active_worker = request_experiment_cancel(experiment_name)
    if not active_worker:
        finish_experiment(experiment_name)
    storage.update_experiment_execution(
        experiment_name,
        "cancelling" if active_worker else "cancelled",
        {"message": "Stop requested. The current model fold will finish before execution exits." if active_worker else "The previous worker is no longer active; stale running status was cleared."},
    )
    updated = storage.get_experiment(experiment_name)
    return ExperimentResponse(
        name=updated["name"],
        description=updated["description"],
        models=updated["models"],
        metrics=updated["metrics"],
        risk_measures=updated["risk_measures"],
        parameters=updated["parameters"],
        metadata=updated["metadata"],
        status=updated["status"],
        execution_result=updated.get("execution_result", {}),
    )


@router.get("/{experiment_name}/predictions")
def get_experiment_predictions(experiment_name: str) -> dict[str, Any]:
    """Return saved out-of-sample prediction rows for research visualization."""

    record = storage.get_experiment(experiment_name)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    if record.get("status") != "completed":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Experiment has no completed run.")

    try:
        predictions = load_experiment_results(experiment_name)
    except ExperimentArtifactError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Persisted prediction artifact is unavailable for this experiment.",
        ) from exc

    required = {"timestamp", "asset_id", "model", "prediction", "actual_volatility"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction artifact is missing required visualization fields: " + ", ".join(missing),
        )

    rows = predictions.loc[:, sorted(required)].tail(2000).copy()
    rows["timestamp"] = rows["timestamp"].map(
        lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value)
    )
    return {
        "experiment_name": experiment_name,
        "prediction_count": int(len(predictions)),
        "returned_count": int(len(rows)),
        "predictions": rows.to_dict(orient="records"),
    }


@router.get(
    "/{experiment_name}",
    response_model=ExperimentResponse,
)
def get_experiment(
    experiment_name: str,
) -> ExperimentResponse:
    """Return one persistently registered experiment."""

    record = storage.get_experiment(
        experiment_name
    )

    if record is not None:
        record = _reconcile_stale_cancellation(record)

    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"Experiment '{experiment_name}' "
                "was not found."
            ),
        )

    return ExperimentResponse(
        name=record["name"],
        description=record[
            "description"
        ],
        models=record["models"],
        metrics=record["metrics"],
        risk_measures=record[
            "risk_measures"
        ],
        parameters=record[
            "parameters"
        ],
        metadata=record[
            "metadata"
        ],
        status=record["status"],
        execution_result=record.get("execution_result", {}),
    )