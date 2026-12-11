from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from io import BytesIO
from typing import Any

from fastapi import APIRouter, HTTPException, status

from backend.app.experiments.cancellation import ExperimentCancelled
from backend.app.experiments.durable_queue import (
    DurableQueueError,
    enqueue_job,
    get_active_job,
    get_latest_job,
    request_cancel,
)

from backend.app.experiments.artifacts import (
    ExperimentArtifactError,
    load_experiment_results,
    save_experiment_artifacts,
)
from backend.app.experiments.configuration import (
    parse_experiment_config,
)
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
    RecordNotFoundError,
    storage,
)


logger = logging.getLogger("avf.research")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())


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


def _eligible_fhs_assets(
    risk_input: Any,
    min_observations: int,
) -> tuple[list[str], dict[str, int]]:
    """Split assets by available OOS history without weakening FHS warm-up."""
    counts = {
        str(asset).strip().upper(): int(count)
        for asset, count in risk_input.groupby("asset_id").size().items()
    }
    eligible = sorted(
        asset for asset, count in counts.items()
        if count > min_observations
    )
    insufficient = {
        asset: count for asset, count in sorted(counts.items())
        if count <= min_observations
    }
    return eligible, insufficient



def _persist_forecast_results(
    experiment_name: str,
    dataset_name: str,
    predictions: Any,
) -> None:
    """Persist every evaluated model's aligned OOS forecasts for API retrieval."""
    required = {
        "model",
        "timestamp",
        "target_timestamp",
        "asset_id",
        "target_return",
        "actual_volatility",
        "prediction",
    }
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(
            "Forecast persistence is missing required columns: " + ", ".join(missing)
        )

    for model_name, model_frame in predictions.groupby("model", sort=True):
        forecasts = [
            {
                "timestamp": row.target_timestamp,
                "origin_timestamp": row.timestamp,
                "asset_id": str(row.asset_id),
                "actual_return": float(row.target_return),
                "actual_volatility": float(row.actual_volatility),
                "predicted_volatility": float(row.prediction),
            }
            for row in model_frame.sort_values(
                ["asset_id", "target_timestamp"], kind="mergesort"
            ).itertuples(index=False)
        ]
        if not forecasts:
            continue
        storage.upsert_forecast({
            "experiment_name": experiment_name,
            "dataset_name": dataset_name,
            "model": str(model_name),
            "forecasts": forecasts,
            "observation_count": len(forecasts),
            "asset_count": len({item["asset_id"] for item in forecasts}),
            "status": "completed",
        })


def _checkpoint_identity(experiment: Any, dataset: dict[str, Any]) -> str:
    """Fingerprint every input that can change model output."""
    payload = {
        "experiment_name": experiment.name,
        "dataset_fingerprint": dataset.get("fingerprint"),
        "pipeline_revision": os.getenv("GITHUB_SHA", "local"),
        "checkpoint_schema": "model-output-v2-frequency-aware",
        "models": list(experiment.models),
        "metrics": list(experiment.metrics),
        "risk_measures": list(experiment.risk_measures),
        "parameters": experiment.parameters or {},
        "metadata": experiment.metadata or {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _checkpoint_paths(identity: str, model: str) -> tuple[str, str]:
    model_key = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return f"checkpoint-{identity}-{model_key}.json", f"checkpoint-{identity}-{model_key}.parquet"


def _load_model_checkpoint(
    experiment_name: str,
    identity: str,
    model: str,
) -> tuple[Any, dict[str, Any]] | None:
    """Load a completed model's immutable output checkpoint from Supabase."""
    import pandas as pd

    manifest_name, frame_name = _checkpoint_paths(identity, model)
    try:
        manifest = json.loads(storage.download_experiment_artifact(experiment_name, manifest_name))
        payload = storage.download_experiment_artifact(experiment_name, frame_name)
    except RecordNotFoundError:
        return None
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Checkpoint metadata for model '{model}' is corrupt.") from exc

    if manifest.get("identity") != identity or manifest.get("model") != model:
        return None
    if manifest.get("sha256") != hashlib.sha256(payload).hexdigest():
        raise RuntimeError(f"Checkpoint data for model '{model}' failed its integrity check.")
    frame = pd.read_parquet(BytesIO(payload))
    if frame.empty or "prediction" not in frame.columns:
        raise RuntimeError(f"Checkpoint data for model '{model}' is invalid.")
    return frame, dict(manifest.get("model_result") or {})


def _save_model_checkpoint(
    experiment_name: str,
    identity: str,
    model: str,
    predictions: Any,
    model_result: dict[str, Any],
    cancel_check,
) -> None:
    """Persist one completed model before starting the next model."""
    if cancel_check():
        raise ExperimentCancelled("Worker lease lost before checkpoint write.")
    frame_buffer = BytesIO()
    predictions.to_parquet(frame_buffer, index=False)
    frame_payload = frame_buffer.getvalue()
    manifest_name, frame_name = _checkpoint_paths(identity, model)
    storage.upload_experiment_artifact(experiment_name, frame_name, frame_payload)
    if cancel_check():
        raise ExperimentCancelled("Worker lease lost before checkpoint commit.")
    manifest = {
        "identity": identity,
        "model": model,
        "sha256": hashlib.sha256(frame_payload).hexdigest(),
        "model_result": model_result,
    }
    storage.upload_experiment_artifact(
        experiment_name,
        manifest_name,
        json.dumps(manifest, sort_keys=True, default=str).encode("utf-8"),
    )


def _fold_checkpoint_filename(identity: str, model: str) -> str:
    """Return the immutable-identity artifact key for a model's fold checkpoint."""
    model_key = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
    return f"fold-checkpoint-{identity}-{model_key}.parquet"


def _load_fold_checkpoint(
    experiment_name: str,
    identity: str,
    model: str,
):
    """Load validated partial walk-forward predictions for safe fold resumption."""
    import pandas as pd

    filename = _fold_checkpoint_filename(identity, model)
    try:
        payload = storage.download_experiment_artifact(experiment_name, filename)
    except RecordNotFoundError:
        return None

    try:
        frame = pd.read_parquet(BytesIO(payload))
    except (ValueError, OSError, ImportError) as exc:
        raise RuntimeError(f"Fold checkpoint for model '{model}' is unreadable.") from exc

    required = {"fold_id", "timestamp", "asset_id", "prediction", "__checkpoint_identity", "__checkpoint_model"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(f"Fold checkpoint for model '{model}' is empty or missing required fields.")
    if not frame["__checkpoint_identity"].eq(identity).all() or not frame["__checkpoint_model"].eq(model).all():
        raise RuntimeError(f"Fold checkpoint identity does not match model '{model}'.")
    if frame.duplicated(["fold_id", "timestamp", "asset_id"]).any():
        raise RuntimeError(f"Fold checkpoint for model '{model}' contains duplicate predictions.")
    return frame.drop(columns=["__checkpoint_identity", "__checkpoint_model"])


def _save_fold_checkpoint(
    experiment_name: str,
    identity: str,
    model: str,
    predictions: Any,
    cancel_check,
) -> None:
    """Persist cumulative completed folds after each successful fold."""
    if cancel_check():
        raise ExperimentCancelled("Worker lease lost before fold checkpoint write.")
    frame = predictions.copy()
    if frame.empty or "fold_id" not in frame.columns:
        raise RuntimeError(f"Cannot save an empty or unindexed fold checkpoint for '{model}'.")
    frame["__checkpoint_identity"] = identity
    frame["__checkpoint_model"] = model
    frame_buffer = BytesIO()
    frame.to_parquet(frame_buffer, index=False)
    storage.upload_experiment_artifact(
        experiment_name,
        _fold_checkpoint_filename(identity, model),
        frame_buffer.getvalue(),
    )
    if cancel_check():
        raise ExperimentCancelled("Worker lease lost after fold checkpoint write.")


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

    import pandas as pd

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
    checkpoint_identity = _checkpoint_identity(experiment, dataset)

    research_dataframe = (
        resolve_research_dataset(
            dataset,
            parameters=parameters,
        )
    )

    total_requested_models = len(parameters.get("ablations") or [m for m in experiment.models if m != "HMM"])
    data_lineage = dict(research_dataframe.attrs.get("data_lineage", {}))
    logger.info(
        "Research job %s: dataset %s resolved with %s research rows; lineage=%s",
        experiment.name, dataset_name, len(research_dataframe), data_lineage,
    )
    storage.update_experiment_execution(
        experiment.name, "running",
        {
            "phase": "forecasting",
            "message": "Dataset prepared; starting walk-forward model evaluation.",
            "dataset_name": dataset_name,
            "research_rows": int(len(research_dataframe)),
            "data_lineage": data_lineage,
            "completed_models": [],
            "total_models": total_requested_models,
            "current_model": None,
        },
    )

    runner = _build_research_runner(
        parameters,
        observation_count=int(research_dataframe["timestamp"].nunique()),
    )
    research_frequency = str(data_lineage.get("research_frequency", "daily")).strip().lower()
    expected_interval_hours = 1.0 if research_frequency == "hourly" else 24.0
    consecutive_mode = "consecutive_hourly" if research_frequency == "hourly" else "consecutive_daily"
    risk_history_mode = str(parameters.get("risk_history_mode", "sampled")).strip().lower()
    supported_history_modes = {"sampled", "consecutive_daily", "consecutive_hourly"}
    if risk_history_mode not in supported_history_modes:
        raise ValueError(
            "risk_history_mode must be 'sampled', 'consecutive_daily', or 'consecutive_hourly'."
        )
    if risk_history_mode.startswith("consecutive_") and risk_history_mode != consecutive_mode:
        raise ValueError(
            f"{risk_history_mode} does not match the resolved {research_frequency} research frequency; "
            f"use {consecutive_mode} or sampled."
        )
    if risk_history_mode.startswith("consecutive_") and runner.splitter.step_size != 1:
        raise ValueError(
            f"{risk_history_mode} risk history requires step_size=1. "
            "Set parameters.step_size to 1; the worker budget may increase substantially."
        )
    if risk_history_mode.startswith("consecutive_") and runner.splitter.test_size != 1:
        raise ValueError(f"{risk_history_mode} risk history requires test_size=1.")
    if risk_history_mode.startswith("consecutive_"):
        for asset_id, asset_rows in research_dataframe.groupby("asset_id", sort=True):
            ordered_timestamps = pd.to_datetime(
                asset_rows["timestamp"], errors="coerce"
            ).sort_values().drop_duplicates()
            gaps_hours = ordered_timestamps.diff().dropna().dt.total_seconds().div(3600)
            tolerance = 0.05 if research_frequency == "hourly" else 6.0
            if not gaps_hours.empty and not gaps_hours.map(
                lambda gap: abs(float(gap) - expected_interval_hours) <= tolerance
            ).all():
                raise ValueError(
                    f"{risk_history_mode} risk history requires consecutive "
                    f"{expected_interval_hours:g}-hour research observations; "
                    f"asset '{asset_id}' contains missing or irregular timestamps."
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
            if cancel_check():
                raise ExperimentCancelled("Experiment stopped by user.")
            checkpoint = _load_model_checkpoint(
                experiment.name, checkpoint_identity, ablation_name
            )
            if checkpoint is not None:
                checkpoint_predictions, checkpoint_result = checkpoint
                predictions.append(checkpoint_predictions)
                model_results[ablation_name] = checkpoint_result
                continue

            storage.update_experiment_execution(
                experiment.name, "running",
                {
                    "phase": "model_running",
                    "message": f"Running walk-forward evaluation for ablation {ablation_name}.",
                    "dataset_name": dataset_name,
                    "research_rows": int(len(research_dataframe)),
                    "completed_models": list(model_results),
                    "total_models": len(ablation_names),
                    "current_model": ablation_name,
                },
            )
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
            _save_model_checkpoint(
                experiment.name, checkpoint_identity, ablation_name,
                ablation_predictions, model_results[ablation_name], cancel_check,
            )
            if cancel_check():
                raise ExperimentCancelled("Experiment stopped by user.")
            logger.info("Research job %s: ablation %s checkpoint saved (%s folds, %s predictions)", experiment.name, ablation_name, ablation_result.fold_count, ablation_result.prediction_count)
            storage.update_experiment_execution(
                experiment.name, "running",
                {
                    "phase": "model_completed",
                    "current_model": None,
                    "message": f"{ablation_name} checkpoint saved.",
                    "completed_models": list(model_results),
                    "total_models": len(ablation_names),
                    "checkpoint_identity": checkpoint_identity,
                },
            )
    else:
        executable_models = [model for model in requested_models if model != "HMM"]
        for model in executable_models:
            if cancel_check():
                raise ExperimentCancelled("Experiment stopped by user.")
            checkpoint = _load_model_checkpoint(
                experiment.name, checkpoint_identity, model
            )
            if checkpoint is not None:
                checkpoint_predictions, checkpoint_result = checkpoint
                predictions.append(checkpoint_predictions)
                model_results[model] = checkpoint_result
                continue

            if model not in SUPPORTED_RESEARCH_MODELS:
                raise ValueError(
                    f"Unsupported research model: {model}"
                )

            logger.info("Research job %s: starting model %s", experiment.name, model)
            storage.update_experiment_execution(
                experiment.name, "running",
                {
                    "phase": "model_running",
                    "message": f"Running walk-forward evaluation for {model}.",
                    "dataset_name": dataset_name,
                    "research_rows": int(len(research_dataframe)),
                    "completed_models": list(model_results),
                    "total_models": len(executable_models),
                    "current_model": model,
                },
            )

            resume_predictions = None
            fold_checkpoint_callback = None
            if model == "Regime-XGBoost":
                resume_predictions = _load_fold_checkpoint(
                    experiment.name, checkpoint_identity, model
                )
                if resume_predictions is not None and not resume_predictions.empty:
                    resumed_folds = int(resume_predictions["fold_id"].nunique())
                    total_folds = len(tuple(runner.splitter.split(research_dataframe)))
                    storage.update_experiment_execution(
                        experiment.name, "running",
                        {
                            "phase": "model_running",
                            "message": f"Resuming Regime-XGBoost from fold {resumed_folds + 1} of {total_folds}.",
                            "dataset_name": dataset_name,
                            "research_rows": int(len(research_dataframe)),
                            "data_lineage": data_lineage,
                            "completed_models": list(model_results),
                            "total_models": len(executable_models),
                            "current_model": model,
                            "completed_folds": resumed_folds,
                            "total_folds": total_folds,
                        },
                    )
                fold_checkpoint_callback = (
                    lambda completed, total, frame, model_name=model: _save_fold_checkpoint(
                        experiment.name,
                        checkpoint_identity,
                        model_name,
                        frame,
                        cancel_check,
                    )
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
                resume_predictions=resume_predictions,
                fold_checkpoint_callback=fold_checkpoint_callback,
                progress_callback=(
                    lambda completed, total, model_name=model: (
                        storage.update_experiment_execution(
                            experiment.name, "running",
                            {
                                "phase": "model_running",
                                "message": f"{model_name}: completed {completed} of {total} walk-forward folds.",
                                "dataset_name": dataset_name,
                                "research_rows": int(len(research_dataframe)),
                                "completed_models": list(model_results),
                                "total_models": len(executable_models),
                                "current_model": model_name,
                                "completed_folds": completed,
                                "total_folds": total,
                            },
                        ) if completed == total or completed % max(1, total // 20) == 0 else None
                    )
                ),
            )

            model_predictions = result.predictions.copy()
            model_predictions["model"] = model
            predictions.append(model_predictions)
            model_results[model] = {
                "fold_count": result.fold_count,
                "prediction_count": result.prediction_count,
            }
            _save_model_checkpoint(
                experiment.name, checkpoint_identity, model,
                model_predictions, model_results[model], cancel_check,
            )
            logger.info("Research job %s: model %s checkpoint saved (%s folds, %s predictions)", experiment.name, model, result.fold_count, result.prediction_count)
            if cancel_check():
                raise ExperimentCancelled("Experiment stopped by user.")
            storage.update_experiment_execution(
                experiment.name, "running",
                {
                    "message": "Model checkpoint saved.",
                    "completed_models": list(model_results),
                    "total_models": len(executable_models),
                    "checkpoint_identity": checkpoint_identity,
                },
            )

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

    # Record the actual out-of-sample origin cadence. The registered source
    # frequency may be intraday even when research preparation aggregates it
    # to daily rows, so this must be derived from saved forecast timestamps.
    cadence_gaps_hours: list[float] = []
    for _, asset_predictions in combined_predictions.groupby("asset_id", sort=True):
        ordered_targets = pd.to_datetime(
            asset_predictions["target_timestamp"], errors="coerce"
        ).sort_values().drop_duplicates()
        if len(ordered_targets) > 1:
            cadence_gaps_hours.extend(
                ordered_targets.diff().dropna().dt.total_seconds().div(3600).tolist()
            )
    median_origin_interval_hours = (
        float(pd.Series(cadence_gaps_hours).median()) if cadence_gaps_hours else None
    )
    max_origin_interval_hours = (
        float(max(cadence_gaps_hours)) if cadence_gaps_hours else None
    )
    evaluation_design = {
        "source_frequency": str(dataset.get("frequency", "unknown")),
        "research_frequency": research_frequency,
        "forecast_horizon": "next_hour" if research_frequency == "hourly" else "next_available_day",
        "realized_variance_method": data_lineage.get("realized_variance_method"),
        "train_size": runner.splitter.train_size,
        "test_size": runner.splitter.test_size,
        "step_size": runner.splitter.step_size,
        "fold_count": len(tuple(runner.splitter.split(research_dataframe))),
        "prediction_origins": int(combined_predictions.groupby(["asset_id", "target_timestamp"]).ngroups),
        "median_origin_interval_hours": median_origin_interval_hours,
        "max_origin_interval_hours": max_origin_interval_hours,
        "origin_cadence": (
            "consecutive_hourly"
            if research_frequency == "hourly" and cadence_gaps_hours and all(abs(gap - 1.0) <= 0.05 for gap in cadence_gaps_hours)
            else "consecutive_daily"
            if research_frequency == "daily" and cadence_gaps_hours and all(abs(gap - 24.0) <= 6.0 for gap in cadence_gaps_hours)
            else "sampled_or_irregular"
        ),
        "risk_history_mode_requested": risk_history_mode,
    }

    logger.info("Research job %s: evaluating %s combined forecasts", experiment.name, len(combined_predictions))
    storage.update_experiment_execution(
        experiment.name, "running",
        {
            "phase": "forecast_evaluation",
            "message": "All model checkpoints saved; calculating forecast metrics.",
            "completed_models": list(model_results),
            "total_models": len(model_results),
            "current_model": None,
            "prediction_rows": int(len(combined_predictions)),
        },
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

    # Persist forecast rows independently of the optional risk stage. A risk
    # warm-up limitation must not hide otherwise completed forecast results.
    logger.info("Research job %s: persisting forecast rows", experiment.name)
    storage.update_experiment_execution(
        experiment.name, "running",
        {
            "phase": "persisting_forecasts",
            "message": "Forecast metrics calculated; persisting out-of-sample forecasts.",
            "completed_models": list(model_results),
            "total_models": len(model_results),
            "prediction_rows": int(len(combined_predictions)),
        },
    )
    _persist_forecast_results(experiment.name, dataset_name, combined_predictions)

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
        logger.info("Research job %s: starting tail-risk evaluation", experiment.name)
        storage.update_experiment_execution(
            experiment.name, "running",
            {
                "phase": "risk_evaluation",
                "message": "Forecasts persisted; evaluating requested tail-risk measures and backtests.",
                "completed_models": list(model_results),
                "total_models": len(model_results),
                "prediction_rows": int(len(combined_predictions)),
            },
        )
        min_risk_observations = _parameter_int(parameters, "risk_min_observations", 250)
        risk_simulations = _parameter_int(parameters, "risk_simulations", 20_000)
        if risk_simulations < 100 or risk_simulations > 100_000:
            raise ValueError("risk_simulations must be between 100 and 100000.")
        risk_seed = _parameter_int(parameters, "risk_random_state", 42)
        model_risk_statuses: list[str] = []
        for model_index, model in enumerate(model_results):
            model_frame = combined_predictions.loc[
                combined_predictions["model"].astype(str) == str(model)
            ].copy()
            risk_input = model_frame.loc[
                :, ["target_timestamp", "asset_id", "target_return", "prediction"]
            ]
            if risk_input.empty:
                raise ValueError(f"No aligned forecast rows available for risk model '{model}'.")

            eligible_assets, insufficient_assets = _eligible_fhs_assets(
                risk_input, min_risk_observations
            )
            if not eligible_assets:
                risk_analysis["models"][str(model)] = {
                    "status": "insufficient_history",
                    "risk_points": 0,
                    "required_prior_observations": min_risk_observations,
                    "available_observations_by_asset": insufficient_assets,
                    "message": (
                        "Forecasts and volatility metrics were evaluated, but FHS VaR/ES "
                        "and VaR backtesting were not run because no asset has enough prior "
                        "out-of-sample observations. The minimum history rule was not relaxed."
                    ),
                }
                model_risk_statuses.append("insufficient_history")
                continue

            risk_points = calculate_fhs_risk_points(
                risk_input,
                assets=eligible_assets,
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
                "status": "partial" if insufficient_assets else "completed",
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
            model_status = "partial" if insufficient_assets else "completed"
            model_risk_statuses.append(model_status)
            risk_history_spans = [
                float(point["history_span_days"])
                for point in risk_points
                if point.get("history_span_days") is not None
            ]
            risk_history_gaps = [
                float(point["history_median_gap_hours"])
                for point in risk_points
                if point.get("history_median_gap_hours") is not None
            ]
            risk_history_modes = sorted({
                str(point.get("history_sampling_mode", "unknown"))
                for point in risk_points
            })
            risk_analysis["models"][str(model)] = {
                "status": model_status,
                "risk_points": len(risk_points),
                "asset_count": len({point["asset_id"] for point in risk_points}),
                "mean_var_95": float(risk_frame["var_95"].mean()),
                "mean_var_99": float(risk_frame["var_99"].mean()),
                "mean_es_95": float(risk_frame["es_95"].mean()),
                "insufficient_history_by_asset": insufficient_assets,
                "required_prior_observations": min_risk_observations,
                "backtests": model_backtests,
                "risk_history": {
                    "sampling_modes": risk_history_modes,
                    "median_sampling_interval_hours": (
                        float(pd.Series(risk_history_gaps).median())
                        if risk_history_gaps else None
                    ),
                    "minimum_history_span_days": (
                        min(risk_history_spans) if risk_history_spans else None
                    ),
                    "maximum_history_span_days": (
                        max(risk_history_spans) if risk_history_spans else None
                    ),
                    "requested_mode": risk_history_mode,
                },
                "backtest_warning": (
                    (
                        "Risk residuals use consecutive daily out-of-sample origins."
                        if evaluation_design["origin_cadence"] == "consecutive_daily"
                        else "Risk residuals use sampled or irregular out-of-sample origins; "
                             "the configured observation lookback therefore spans more calendar time "
                             "than the same number of consecutive daily observations."
                    )
                    + " Interpret 99% VaR tests cautiously when expected exceptions are low."
                ),
            }

        if model_risk_statuses and all(
            item == "insufficient_history" for item in model_risk_statuses
        ):
            risk_analysis["status"] = "insufficient_history"
        elif any(item != "completed" for item in model_risk_statuses):
            risk_analysis["status"] = "partial"
        else:
            risk_analysis["status"] = "completed"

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
        "evaluation_design": evaluation_design,
        "data_lineage": data_lineage,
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
        "data_lineage": data_lineage,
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
        "evaluation_design": evaluation_design,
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
    """Reconcile displayed experiment state with the durable queue state."""
    name = str(record.get("name", ""))
    current_status = record.get("status")
    if current_status not in {"queued", "running", "cancelling"} or not name:
        return record

    try:
        active_job = get_active_job(name)
        if active_job is not None:
            queue_status = str(active_job.get("status", "queued"))
            mapped_status = {
                "queued": "queued",
                "running": "running",
                "cancel_requested": "cancelling",
            }.get(queue_status)
            if mapped_status and mapped_status != current_status:
                message = {
                    "queued": "Queued — waiting for a worker to claim this experiment.",
                    "running": "Worker claimed this experiment; evaluation is in progress.",
                    "cancelling": "Cancellation requested; worker is stopping cooperatively.",
                }[mapped_status]
                storage.update_experiment_execution(name, mapped_status, {"message": message})
                return storage.get_experiment(name) or {**record, "status": mapped_status}
            return record
        latest_job = get_latest_job(name)
    except DurableQueueError:
        # A temporary queue read failure must not be presented as a terminal state.
        return record

    if latest_job and latest_job.get("status") in {"completed", "failed", "cancelled"}:
        final_status = str(latest_job["status"])
        if current_status != final_status:
            message = latest_job.get("last_error") or f"Durable worker job finished with status '{final_status}'."
            storage.update_experiment_execution(name, final_status, {"message": message})
            return storage.get_experiment(name) or {**record, "status": final_status}

    # No active or terminal job exists: do not pretend evaluation is running.
    storage.update_experiment_execution(
        name, "failed",
        {"error": "No durable queue job exists for this experiment; submit it again to evaluate."},
    )
    return storage.get_experiment(name) or {**record, "status": "failed"}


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


@router.post(
    "/run",
    response_model=ExperimentRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def run_experiment(
    request: ExperimentRunRequest,
) -> ExperimentRunResponse:
    """Persist jobs in Supabase; independent workers claim and execute them."""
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
        try:
            if get_active_job(name):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Experiment '{name}' already has an active durable job.",
                )
        except DurableQueueError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Durable experiment queue is unavailable. No job was submitted.",
            ) from exc

    queued: list[str] = []
    try:
        for name in names:
            enqueue_job(name)
            queued.append(name)
            storage.update_experiment_execution(
                name, "queued",
                {"message": "Queued — waiting for a worker to claim this experiment."},
            )
    except Exception as exc:
        # A partial batch is explicitly cancelled rather than left as phantom running work.
        for queued_name in queued:
            try:
                request_cancel(queued_name)
                storage.update_experiment_execution(
                    queued_name, "cancelling",
                    {"message": "Batch submission rolled back after another job could not be queued."},
                )
            except Exception:
                pass
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Unable to submit the complete experiment batch: {str(exc)[:300]}",
        ) from exc

    return ExperimentRunResponse(
        experiment_count=len(names),
        successful_count=0,
        failed_count=0,
        all_successful=False,
        results=[
            ExperimentRunResultResponse(
                name=name,
                status="running",
                result={"message": "Accepted into the durable queue. Refresh for status and results."},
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
    """Persist a cooperative cancellation request for the independent worker."""
    record = storage.get_experiment(experiment_name)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    record = _reconcile_stale_cancellation(record)

    if record.get("status") not in {"queued", "running"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Experiment is not queued or running (current status: {record.get('status')}).",
        )

    try:
        accepted = request_cancel(experiment_name)
        if not accepted:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No active durable job exists for this experiment.",
            )
        active_job = get_active_job(experiment_name)
        next_status = "cancelling" if active_job else "cancelled"
        message = (
            "Stop requested. The worker will stop at its next cooperative cancellation check."
            if active_job and active_job.get("status") != "queued"
            else "Queued job was cancelled before a worker claimed it."
        )
        storage.update_experiment_execution(experiment_name, next_status, {"message": message})
    except DurableQueueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Durable cancellation service is unavailable.",
        ) from exc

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


@router.delete("/{experiment_name}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(experiment_name: str) -> None:
    """Delete an experiment and its dependent research results."""
    record = storage.get_experiment(experiment_name)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment was not found.")
    try:
        active_job = get_active_job(experiment_name)
    except DurableQueueError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Unable to verify worker state; deletion was not performed.") from exc
    if active_job is not None or str(record.get("status", "")).lower() in {"queued", "running", "cancelling"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Stop the experiment and wait for the worker to finish before deleting it.")
    storage.delete_experiment(experiment_name)
    return None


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