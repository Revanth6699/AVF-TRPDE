from __future__ import annotations

import pytest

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
