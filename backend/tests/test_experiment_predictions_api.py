from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException

from backend.app.api.v1 import experiments
from backend.app.storage import DuckDBStorage


def test_experiment_prediction_endpoint_returns_saved_oos_rows(tmp_path, monkeypatch):
    store = DuckDBStorage(tmp_path / "experiment-predictions.duckdb")
    store.save_experiment({
        "name": "volatility-test",
        "description": "test",
        "models": ["EWMA"],
        "metrics": ["MAE"],
        "risk_measures": [],
        "parameters": {},
        "metadata": {},
        "status": "completed",
        "execution_result": {"status": "completed"},
    })
    frame = pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-01-02"),
        "asset_id": "BTCUSDT",
        "model": "EWMA",
        "prediction": 0.012,
        "actual_volatility": 0.011,
    }])
    monkeypatch.setattr(experiments, "storage", store)
    monkeypatch.setattr(experiments, "load_experiment_results", lambda name: frame)

    response = experiments.get_experiment_predictions("volatility-test")

    assert response["prediction_count"] == 1
    assert response["returned_count"] == 1
    assert response["predictions"][0] == {
        "timestamp": "2026-01-02T00:00:00",
        "asset_id": "BTCUSDT",
        "model": "EWMA",
        "prediction": 0.012,
        "actual_volatility": 0.011,
    }


def test_experiment_prediction_endpoint_rejects_uncompleted_experiment(tmp_path, monkeypatch):
    store = DuckDBStorage(tmp_path / "experiment-predictions-unfinished.duckdb")
    store.save_experiment({
        "name": "unfinished",
        "description": "",
        "models": ["EWMA"],
        "metrics": ["MAE"],
        "risk_measures": [],
        "parameters": {},
        "metadata": {},
        "status": "configured",
    })
    monkeypatch.setattr(experiments, "storage", store)

    with pytest.raises(HTTPException) as error:
        experiments.get_experiment_predictions("unfinished")

    assert error.value.status_code == 409
