from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest

from backend.app.api.v1 import experiments as experiment_api


def test_regime_xgboost_fold_checkpoint_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    objects: dict[tuple[str, str], bytes] = {}

    def upload(experiment_name: str, filename: str, payload: bytes) -> str:
        objects[(experiment_name, filename)] = payload
        return filename

    def download(experiment_name: str, filename: str) -> bytes:
        return objects[(experiment_name, filename)]

    monkeypatch.setattr(experiment_api.storage, "upload_experiment_artifact", upload)
    monkeypatch.setattr(experiment_api.storage, "download_experiment_artifact", download)

    predictions = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-04", "2024-01-09"]),
            "asset_id": ["BTCUSD", "BTCUSD"],
            "prediction": [0.012, 0.014],
            "fold_id": [1, 2],
            "actual_volatility": [0.011, 0.013],
        }
    )

    experiment_api._save_fold_checkpoint(
        "checkpoint-test",
        "dataset-model-identity",
        "Regime-XGBoost",
        predictions,
        lambda: False,
    )
    restored = experiment_api._load_fold_checkpoint(
        "checkpoint-test",
        "dataset-model-identity",
        "Regime-XGBoost",
    )

    assert restored is not None
    pd.testing.assert_frame_equal(
        restored.sort_index(axis=1),
        predictions.sort_index(axis=1),
    )
    assert len(objects) == 1


def test_fold_checkpoint_refuses_to_write_after_lease_loss() -> None:
    predictions = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-04"]),
            "asset_id": ["BTCUSD"],
            "prediction": [0.012],
            "fold_id": [1],
        }
    )

    with pytest.raises(experiment_api.ExperimentCancelled, match="lease lost"):
        experiment_api._save_fold_checkpoint(
            "checkpoint-test",
            "dataset-model-identity",
            "Regime-XGBoost",
            predictions,
            lambda: True,
        )
