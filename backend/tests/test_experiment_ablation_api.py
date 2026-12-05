from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import backend.app.api.v1.experiments as experiment_api
from backend.app.schemas.experiment import ExperimentRequest, ExperimentRunRequest


def _research_fixture() -> pd.DataFrame:
    # Reuse the repository's established controlled market fixture rather
    # than independent noise that can create pathological HMM covariance.
    from test_walk_forward_controlled import make_controlled_data

    frame = make_controlled_data().copy()
    frame["target_timestamp"] = frame.groupby("asset_id", sort=False)["timestamp"].shift(-1)
    frame["target_return"] = frame.groupby("asset_id", sort=False)["return"].shift(-1)
    frame = frame.dropna(subset=["target_timestamp", "target_return"])
    return frame.iloc[:125].copy().reset_index(drop=True)


def test_experiment_executor_runs_locked_a0_to_a3_ablations(monkeypatch) -> None:
    frame = _research_fixture()
    monkeypatch.setattr(
        experiment_api,
        "_resolve_registered_dataset",
        lambda record, parameters: ("synthetic-fixture", {"name": "synthetic-fixture"}),
    )
    monkeypatch.setattr(
        experiment_api,
        "resolve_research_dataset",
        lambda dataset, parameters: frame.copy(),
    )

    saved = {}

    def fake_save_artifacts(name, metadata, predictions):
        saved["predictions"] = predictions.copy()
        return {
            "metadata": SimpleNamespace(
                path=Path("metadata.json"),
                artifact_type="json",
                size_bytes=10,
            ),
            "predictions": SimpleNamespace(
                path=Path("predictions.parquet"),
                artifact_type="parquet",
                size_bytes=20,
            ),
        }

    monkeypatch.setattr(
        experiment_api,
        "save_experiment_artifacts",
        fake_save_artifacts,
    )
    risk_points = [
        {
            "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(days=index),
            "asset_id": "SYNTH",
            "var_95": 0.02,
            "var_99": 0.03,
            "es_95": 0.025,
            "actual_return": -0.01 if index == 1 else 0.005,
            "forecast_volatility": 0.01,
            "history_count": 100 + index,
        }
        for index in range(3)
    ]
    monkeypatch.setattr(
        experiment_api,
        "calculate_fhs_risk_points",
        lambda *args, **kwargs: risk_points,
    )
    monkeypatch.setattr(experiment_api.storage, "upsert_risk", lambda record: None)
    monkeypatch.setattr(experiment_api.storage, "upsert_forecast", lambda record: None)

    records = {}

    def fake_save_experiment(record):
        records[record["name"]] = record

    monkeypatch.setattr(
        experiment_api.storage,
        "save_experiment",
        fake_save_experiment,
    )
    monkeypatch.setattr(
        experiment_api.storage,
        "get_experiment",
        lambda name: records.get(name),
    )
    monkeypatch.setattr(
        experiment_api.storage,
        "update_experiment_execution",
        lambda name, status, result=None: records[name].update(
            {"status": status, "execution_result": result or {}}
        ),
    )

    created = experiment_api.create_experiment(
        ExperimentRequest(
            name="ablation-smoke",
            description="Synthetic A0-A3 API regression",
            models=["XGBoost"],
            metrics=["MAE", "RMSE", "QLIKE"],
            risk_measures=["VaR95", "VaR99", "ES95"],
            parameters={
                "risk_min_observations": 2,
                "train_size": 120,
                "test_size": 1,
                "step_size": 1,
                "ablations": ["A0", "A1", "A2", "A3"],
                "xgb_n_estimators": 4,
                "xgb_max_depth": 2,
                "hmm_n_iter": 20,
                "bootstrap_samples": 100,
            },
            metadata={"fixture": True},
        )
    )
    assert created.status == "configured"

    enqueued = []
    monkeypatch.setattr(
        experiment_api,
        "get_active_job",
        lambda name: None,
    )
    monkeypatch.setattr(
        experiment_api,
        "enqueue_job",
        lambda name: enqueued.append(name) or {"id": "synthetic-job"},
    )
    run_response = experiment_api.run_experiment(
        ExperimentRunRequest(experiment_names=["ablation-smoke"]),
    )

    assert run_response.all_successful is False
    assert run_response.successful_count == 0
    assert run_response.failed_count == 0
    assert run_response.results[0].status == "running"
    assert enqueued == ["ablation-smoke"]

    # Execute the same research boundary used by the independent worker.
    record = records["ablation-smoke"]
    configuration = experiment_api.parse_experiment_config(
        experiment_api._registered_experiment_config(record)
    )
    result = experiment_api._execute_research(
        configuration.experiments[0],
        record,
        lambda: False,
    )
    experiment_api.storage.update_experiment_execution(
        "ablation-smoke", "completed", result
    )
    result = records["ablation-smoke"]["execution_result"]
    assert records["ablation-smoke"]["status"] == "completed"
    assert result["status"] == "completed"
    assert result["risk_analysis"]["status"] == "completed"
    assert result["risk_analysis"]["models"]
    assert result["ablations_executed"] == ["A0", "A1", "A2", "A3"]
    assert result["models_executed"] == ["A0", "A1", "A2", "A3"]
    assert result["prediction_rows"] == 20
    assert {"target_timestamp", "target_return"}.issubset(
        set(saved["predictions"].columns)
    )
    assert set(result["model_results"]) == {"A0", "A1", "A2", "A3"}
    assert set(result["evaluation"]["assets"]) == {"SYNTH"}
    assert result["artifacts"]["metadata"]["size_bytes"] == 10
