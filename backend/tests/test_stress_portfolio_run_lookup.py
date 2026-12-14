from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.api.v1 import stress, stress_shocks
from backend.app.schemas.stress import StressRunRequest


def _portfolio():
    # Distinct volatility blocks produce observable low/medium/high regime
    # transitions without depending on any model-specific HMM state output.
    returns = np.concatenate([
        np.full(35, 0.0005),
        np.tile([0.025, -0.023], 30),
        np.tile([0.004, -0.003], 35),
    ])
    series = [
        {
            "timestamp": timestamp.isoformat(),
            "net_return": float(value),
        }
        for timestamp, value in zip(
            pd.date_range("2023-01-01", periods=len(returns), freq="h", tz="UTC"),
            returns,
        )
    ]
    return {
        "experiment_name": "stress-regression",
        "dataset_name": "fixture",
        "strategy": "static",
        "status": "completed",
        "return_series": series,
    }


def test_hypothetical_shocks_resolve_immutable_portfolio_run(monkeypatch):
    portfolio = _portfolio()
    monkeypatch.setattr(stress_shocks.storage, "get_portfolio", lambda *_: None)
    monkeypatch.setattr(
        stress_shocks.storage,
        "list_portfolio_runs",
        lambda *_: [portfolio],
    )
    monkeypatch.setattr(stress_shocks.storage, "upsert_report", lambda *_: None)

    response = stress_shocks.run_portfolio_shocks(
        stress_shocks.StressShockRequest(
            experiment_name="stress-regression",
            strategy="static",
            scenarios=[
                stress_shocks.PortfolioShock(
                    name="test-shock",
                    immediate_shock=-0.10,
                    subsequent_period_return=0.0,
                    horizon_periods=0,
                )
            ],
        )
    )

    assert response["baseline_observations"] == len(portfolio["return_series"])
    assert response["results"][0]["stressed_nav_from_initial_capital"] > 0


def test_historical_stress_generates_volatility_regime_transitions(monkeypatch):
    portfolio = _portfolio()
    saved = []
    monkeypatch.setattr(stress.storage, "get_portfolio", lambda *_: None)
    monkeypatch.setattr(
        stress.storage,
        "list_portfolio_runs",
        lambda *_: [portfolio],
    )
    monkeypatch.setattr(stress.storage, "save_stress_result", lambda record: saved.append(record))

    response = stress.run_stress(
        StressRunRequest(experiment_name="stress-regression", strategy="static")
    )

    transition = next(row for row in response.results if row["scenario"] == "regime_transition")
    assert transition["observation_count"] > 0
    assert response.summary["valid_scenario_count"] == 5
    assert saved and saved[0]["status"] == "completed"
    assert "tertiles of trailing portfolio volatility" in saved[0]["summary"]["method"]
