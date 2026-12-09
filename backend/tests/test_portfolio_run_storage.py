from __future__ import annotations

from backend.app.storage import DuckDBStorage


def _record(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "experiment_name": "same-experiment",
        "dataset_name": "btc",
        "strategy": "static",
        "positions": [],
        "return_series": [],
        "performance": {"transaction_cost_rate": 0.001, "periods_per_year": 8766},
        "observation_count": 0,
        "asset_count": 1,
        "status": "completed",
        "configuration": {"transaction_cost_rate": 0.001},
        "created_at": "2026-12-09T12:00:00+00:00",
    }


def test_portfolio_runs_allow_repeated_experiment_strategy_and_preserve_records(tmp_path):
    storage = DuckDBStorage(tmp_path / "portfolio-runs.duckdb")

    first = _record("run-001")
    second = _record("run-002")

    storage.save_portfolio_run(first)
    storage.save_portfolio_run(second)

    saved = storage.list_portfolio_runs("same-experiment")

    assert {item["run_id"] for item in saved} == {"run-001", "run-002"}
    assert all(item["strategy"] == "static" for item in saved)
    assert storage.get_portfolio_run("run-001") == first
    assert storage.get_portfolio_run("run-002") == second
    assert saved[0]["configuration"]["transaction_cost_rate"] == 0.001
    assert saved[0]["performance"]["periods_per_year"] == 8766
