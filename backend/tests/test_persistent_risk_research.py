from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.api.v1 import risk_research, stress_shocks
from backend.app.schemas.risk import RiskRequest


def _risk_request() -> RiskRequest:
    return RiskRequest(
        experiment_name="risk-research-test",
        dataset_name="synthetic",
        model="EWMA",
        assets=["BTCUSD"],
        confidence_levels=[0.95, 0.99],
        start_timestamp=pd.Timestamp("2024-01-01"),
        end_timestamp=pd.Timestamp("2025-12-31"),
    )


def _risk_record() -> dict:
    timestamps = pd.date_range("2024-01-02", periods=300, freq="B")
    returns = np.full(300, 0.001, dtype=float)
    returns[[30, 31, 90, 150, 151, 220, 280]] = -0.04
    points = [
        {
            "timestamp": timestamp.isoformat(),
            "asset_id": "BTCUSD",
            "var_95": 0.02,
            "var_99": 0.035,
            "es_95": 0.03,
            "actual_return": float(actual),
            "forecast_volatility": 0.01,
            "history_count": 250,
        }
        for timestamp, actual in zip(timestamps, returns, strict=True)
    ]
    return {
        "experiment_name": "risk-research-test",
        "dataset_name": "synthetic",
        "model": "EWMA",
        "risk_points": points,
        "observation_count": len(points),
        "asset_count": 1,
        "status": "completed",
    }


def test_persisted_var_backtest_and_risk_evaluation(monkeypatch) -> None:
    saved_reports: dict[str, dict] = {}
    record = _risk_record()
    monkeypatch.setattr(risk_research.storage, "get_risk", lambda experiment, model: record)
    monkeypatch.setattr(
        risk_research.storage,
        "upsert_report",
        lambda value: saved_reports.__setitem__(value["report_type"], value),
    )
    monkeypatch.setattr(
        risk_research.storage,
        "list_reports",
        lambda experiment: list(saved_reports.values()),
    )

    backtest = risk_research.persist_var_backtest(_risk_request())
    assert len(backtest["results"]) == 2
    assert backtest["results"][0]["transition_counts"].keys() == {"n00", "n01", "n10", "n11"}
    assert "risk_backtest__EWMA" in saved_reports

    evaluation = risk_research.evaluate_risk_forecasts(_risk_request())
    assert len(evaluation["results"]) == 2
    assert np.isfinite(evaluation["results"][0]["var_quantile_score"])
    assert evaluation["results"][0]["exception_count"] > 0
    assert "risk_evaluation__EWMA" in saved_reports

    restored = risk_research.get_saved_risk_research("risk-research-test", "EWMA")
    assert restored["backtest"]["results"] == backtest["results"]
    assert restored["evaluation"]["results"] == evaluation["results"]


def test_hypothetical_portfolio_shocks_are_deterministic_and_persisted(monkeypatch) -> None:
    saved_reports: dict[str, dict] = {}
    portfolio = {
        "experiment_name": "portfolio-shock-test",
        "dataset_name": "synthetic",
        "strategy": "static",
        "status": "completed",
        "return_series": [
            {"net_return": 0.01},
            {"net_return": -0.02},
            {"net_return": 0.03},
        ],
    }
    monkeypatch.setattr(stress_shocks.storage, "get_portfolio", lambda experiment, strategy: portfolio)
    monkeypatch.setattr(
        stress_shocks.storage,
        "upsert_report",
        lambda value: saved_reports.__setitem__(value["report_type"], value),
    )

    result = stress_shocks.run_portfolio_shocks(
        stress_shocks.StressShockRequest(
            experiment_name="portfolio-shock-test",
            strategy="static",
            scenarios=[
                {
                    "name": "down-10",
                    "immediate_shock": -0.10,
                    "subsequent_period_return": 0.0,
                    "horizon_periods": 0,
                }
            ],
        )
    )

    expected_baseline = (1.01 * 0.98 * 1.03)
    assert np.isclose(result["baseline_nav_from_initial_capital"], expected_baseline)
    assert np.isclose(result["results"][0]["stressed_nav_from_initial_capital"], expected_baseline * 0.9)
    assert "stress_shocks__static" in saved_reports
