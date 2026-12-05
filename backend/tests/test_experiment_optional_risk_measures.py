from __future__ import annotations

import pandas as pd
import pytest

from backend.app.api.v1.experiments import _eligible_fhs_assets

from backend.app.experiments.configuration import (
    ExperimentConfigurationError,
    parse_experiment_config,
)


def _config(risk_measures: list[str]) -> dict:
    return {
        "experiments": [
            {
                "name": "forecast-only",
                "description": "Forecast evaluation without an attached risk run.",
                "models": ["EWMA"],
                "metrics": ["MAE"],
                "risk_measures": risk_measures,
                "parameters": {},
                "metadata": {},
            }
        ]
    }


def test_experiment_can_be_created_without_risk_measures() -> None:
    configuration = parse_experiment_config(_config([]))

    assert configuration.experiment_count == 1
    assert configuration.experiments[0].risk_measures == ()


def test_experiment_still_rejects_unsupported_risk_measures() -> None:
    with pytest.raises(ExperimentConfigurationError, match="unsupported risk measures"):
        parse_experiment_config(_config(["VaR97"]))



def test_fhs_history_below_minimum_is_reported_without_lowering_threshold() -> None:
    predictions = pd.DataFrame({
        "asset_id": ["BTCUSDT"] * 142,
        "target_return": [0.001] * 142,
        "prediction": [0.02] * 142,
    })

    eligible, insufficient = _eligible_fhs_assets(predictions, 250)

    assert eligible == []
    assert insufficient == {"BTCUSDT": 142}


def test_fhs_history_is_checked_per_asset() -> None:
    predictions = pd.DataFrame({
        "asset_id": ["BTCUSDT"] * 251 + ["ETHUSDT"] * 249,
        "target_return": [0.001] * 500,
        "prediction": [0.02] * 500,
    })

    eligible, insufficient = _eligible_fhs_assets(predictions, 250)

    assert eligible == ["BTCUSDT"]
    assert insufficient == {"ETHUSDT": 249}
