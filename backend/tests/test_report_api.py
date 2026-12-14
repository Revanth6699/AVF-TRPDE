from __future__ import annotations

import pandas as pd

from backend.app.api.v1 import reports
from backend.app.schemas.report import ReportRequest
from backend.app.storage import DuckDBStorage


def test_report_api_generates_and_persists_markdown_and_json(tmp_path, monkeypatch) -> None:
    store = DuckDBStorage(tmp_path / "report-api.duckdb")
    store.save_dataset(
        {
            "name": "dataset-r",
            "source": "parquet",
            "frequency": "daily",
            "assets": ["AAA"],
            "start_timestamp": "2024-01-01",
            "end_timestamp": "2024-02-01",
            "row_count": 20,
            "fingerprint": "fingerprint-r",
            "status": "registered",
        }
    )
    store.save_experiment(
        {
            "name": "experiment-r",
            "description": "",
            "models": ["EWMA"],
            "metrics": ["MAE", "RMSE", "QLIKE"],
            "risk_measures": [],
            "parameters": {"dataset_name": "dataset-r"},
            "metadata": {},
            "status": "completed",
        }
    )
    monkeypatch.setattr(reports, "storage", store)
    monkeypatch.setenv("AVF_REPORT_OUTPUT_DIR", str(tmp_path))

    request = ReportRequest(
        experiment_name="experiment-r",
        dataset_name="dataset-r",
        report_type="research_summary",
        start_timestamp="2024-01-01T00:00:00",
        end_timestamp="2024-02-01T00:00:00",
    )
    registered = reports.create_report(request)
    assert registered.status == "requested"

    result = reports.run_report(request)
    assert result.status == "completed"
    assert {artifact.artifact_type for artifact in result.reports[0].artifacts} == {"json", "markdown"}
    assert all((tmp_path / artifact.path).exists() for artifact in result.reports[0].artifacts)

    stored = store.get_report("experiment-r", "research_summary")
    assert stored is not None
    assert stored["status"] == "completed"
    assert any(section["title"] == "Interpretation and limitations" for section in stored["sections"])



def test_report_includes_immutable_portfolio_runs_and_discloses_stress_attribution(tmp_path, monkeypatch) -> None:
    store = DuckDBStorage(tmp_path / "report-immutable-runs.duckdb")
    store.save_dataset(
        {
            "name": "dataset-r",
            "source": "parquet",
            "frequency": "hourly",
            "assets": ["AAA"],
            "start_timestamp": "2024-01-01",
            "end_timestamp": "2024-02-01",
            "row_count": 20,
            "fingerprint": "fingerprint-r",
            "status": "registered",
        }
    )
    store.save_experiment(
        {
            "name": "experiment-r",
            "description": "",
            "models": ["EWMA"],
            "metrics": ["MAE", "RMSE", "QLIKE"],
            "risk_measures": [],
            "parameters": {"dataset_name": "dataset-r"},
            "metadata": {},
            "status": "completed",
        }
    )
    store.save_portfolio_run(
        {
            "run_id": "run-ewma-buy-hold",
            "created_at": "2024-01-02T00:00:00Z",
            "experiment_name": "experiment-r",
            "dataset_name": "dataset-r",
            "strategy": "buy_and_hold",
            "status": "completed",
            "return_series": [
                {"timestamp": "2024-01-02T00:00:00Z", "net_return": 0.01, "forecast_model": "EWMA"},
                {"timestamp": "2024-01-03T00:00:00Z", "net_return": -0.005, "forecast_model": "EWMA"},
            ],
            "performance": {"net_pnl": 0.00495, "max_drawdown": -0.005},
            "configuration": {"model": "EWMA"},
        }
    )
    store.save_stress_result(
        {
            "experiment_name": "experiment-r",
            "strategy": "buy_and_hold",
            "results": [{"scenario": "high_volatility"}],
            "summary": {"valid_scenario_count": 1},
            "status": "completed",
        }
    )
    monkeypatch.setattr(reports, "storage", store)
    request = ReportRequest(
        experiment_name="experiment-r",
        dataset_name="dataset-r",
        report_type="research_summary",
        start_timestamp="2024-01-01T00:00:00Z",
        end_timestamp="2024-02-01T00:00:00Z",
        include_forecasts=False,
        include_risk=False,
        include_portfolio=True,
        include_stress=True,
        include_statistical_tests=False,
    )
    start, end = reports._validate_request(request)
    sections = {section.title: section.content for section in reports._build_sections(request, start, end)}
    assert "buy_and_hold (EWMA, run_id=run-ewma-buy-hold)" in sections["Portfolio results"]
    assert "Attribution coverage warning: EWMA / static: 0 run(s); expected exactly one." in sections["Portfolio results"]
    assert "Attribution limitation" in sections["Stress-test results"]
    assert "must not be interpreted as separate stress results for each forecast model" in sections["Stress-test results"]



def test_report_uses_sampled_portfolio_metrics_for_irregular_return_series(tmp_path, monkeypatch) -> None:
    store = DuckDBStorage(tmp_path / "report-sampled-portfolio.duckdb")
    store.save_dataset(
        {
            "name": "dataset-r", "source": "parquet", "frequency": "hourly",
            "assets": ["AAA"], "start_timestamp": "2023-01-01",
            "end_timestamp": "2026-12-31", "row_count": 100,
            "fingerprint": "fingerprint-r", "status": "registered",
        }
    )
    store.save_experiment(
        {
            "name": "experiment-r", "description": "", "models": ["XGBoost"],
            "metrics": ["MAE", "RMSE", "QLIKE"], "risk_measures": [],
            "parameters": {"dataset_name": "dataset-r"}, "metadata": {}, "status": "completed",
        }
    )
    timestamps = pd.date_range("2024-01-01", periods=3, freq="61h")
    store.save_portfolio_run(
        {
            "run_id": "run-sampled-xgb", "created_at": "2024-01-01T00:00:00Z",
            "experiment_name": "experiment-r", "dataset_name": "dataset-r",
            "strategy": "risk_targeted", "status": "completed",
            "return_series": [
                {"timestamp": timestamp.isoformat() + "Z", "net_return": value, "forecast_model": "XGBoost"}
                for timestamp, value in zip(timestamps, [-0.04, 0.01, -0.02], strict=True)
            ],
            "performance": {
                "net_pnl": None, "max_drawdown": None,
                "sampled_observation_compound_return": -0.049792,
                "sampled_observation_max_drawdown": -0.02,
                "sampled_net_compound_return": -0.049792,
                "sampled_return_path_only": 1,
                "sampling_gap_multiple": 61,
            },
            "configuration": {"model": "XGBoost"},
        }
    )
    monkeypatch.setattr(reports, "storage", store)
    request = ReportRequest(
        experiment_name="experiment-r", dataset_name="dataset-r", report_type="research_summary",
        start_timestamp="2024-01-01T00:00:00", end_timestamp="2024-01-10T00:00:00",
        include_forecasts=False, include_risk=False, include_portfolio=True,
        include_stress=False, include_statistical_tests=False,
    )
    start, end = reports._validate_request(request)
    sections = {section.title: section.content for section in reports._build_sections(request, start, end)}
    portfolio = sections["Portfolio results"]
    assert "risk_targeted (XGBoost, run_id=run-sampled-xgb)" in portfolio
    assert "full-run sampled-observation compound return=-0.049792" in portfolio
    # Recompute from saved returns rather than trusting the stale stored field.
    assert "full-run sampled-observation max drawdown=-0.049792" in portfolio
    assert "peak=initial capital" in portfolio
    assert "trough=2024-01-06T02:00:00" in portfolio
    assert "recovery=not recovered by final saved observation" in portfolio
    assert "report-window sampled-observation compound return=" in portfolio
    assert "report-window sampled-observation max drawdown=" in portfolio
    assert "median saved-observation gap=61h" in portfolio
    assert "not continuous hourly-period returns or drawdowns" in portfolio
    assert "selected-period net return=" not in portfolio


def test_report_computes_var_backtesting_and_discloses_irregular_exception_spacing(tmp_path, monkeypatch) -> None:
    store = DuckDBStorage(tmp_path / "report-var-backtest.duckdb")
    store.save_dataset(
        {
            "name": "dataset-r", "source": "parquet", "frequency": "hourly",
            "assets": ["AAA"], "start_timestamp": "2024-01-01",
            "end_timestamp": "2024-02-01", "row_count": 20,
            "fingerprint": "fingerprint-r", "status": "registered",
        }
    )
    store.save_experiment(
        {
            "name": "experiment-r", "description": "", "models": ["EWMA"],
            "metrics": ["MAE", "RMSE", "QLIKE"], "risk_measures": [],
            "parameters": {"dataset_name": "dataset-r"}, "metadata": {}, "status": "completed",
        }
    )
    timestamps = pd.date_range("2024-01-01", periods=12, freq="61h")
    returns = [0.001, -0.03, -0.04, 0.002, 0.001, 0.003, 0.001, 0.002, 0.001, 0.003, 0.002, 0.001]
    store.save_risk(
        {
            "experiment_name": "experiment-r", "dataset_name": "dataset-r", "model": "EWMA",
            "status": "completed", "observation_count": len(returns), "asset_count": 1,
            "risk_points": [
                {
                    "timestamp": timestamp.isoformat(), "asset_id": "AAA",
                    "actual_return": actual, "var_95": 0.01, "var_99": 0.02, "es_95": 0.03,
                }
                for timestamp, actual in zip(timestamps, returns, strict=True)
            ],
        }
    )
    monkeypatch.setattr(reports, "storage", store)
    request = ReportRequest(
        experiment_name="experiment-r", dataset_name="dataset-r", report_type="research_summary",
        start_timestamp="2024-01-01T00:00:00", end_timestamp="2024-02-15T00:00:00",
        include_forecasts=False, include_risk=True, include_portfolio=False,
        include_stress=False, include_statistical_tests=False,
    )
    start, end = reports._validate_request(request)
    sections = {section.title: section.content for section in reports._build_sections(request, start, end)}
    backtest = sections["VaR backtesting and risk forecast evaluation"]
    assert "EWMA / AAA / VaR95" in backtest
    assert "exact binomial p=" in backtest
    assert "Christoffersen independence p=" in backtest
    assert "conditional-coverage p=" in backtest
    assert "exception transitions n01=" in backtest
    assert "Clopper-Pearson interval" in backtest
    assert "median gap between saved risk observations=61 hours" in sections["Tail-risk estimates"]
    assert "not every intervening hour" in sections["Tail-risk estimates"]


def test_report_listing_excludes_internal_artifact_records(tmp_path, monkeypatch) -> None:
    store = DuckDBStorage(tmp_path / "report-list-filter.duckdb")
    monkeypatch.setattr(reports, "storage", store)

    store.save_report({
        "experiment_name": "experiment-r",
        "dataset_name": "dataset-r",
        "report_type": "full_research_report",
        "generated_at": "2026-12-14T05:42:31Z",
        "sections": [{"title": "Research configuration", "content": "saved", "metrics": {}}],
        "status": "completed",
    })
    # Internal risk/stress snapshots share avf_reports in Supabase but are
    # not user-facing reports and use object-shaped sections.
    store.save_report({
        "experiment_name": "experiment-r",
        "dataset_name": "dataset-r",
        "report_type": "risk_backtest__EWMA",
        "generated_at": "2026-12-14T05:40:00Z",
        "sections": {"model": "EWMA", "observation_count": 372},
        "status": "completed",
    })

    listed = reports.list_reports()
    assert len(listed) == 1
    assert listed[0].report_type == "full_research_report"

    selected = reports.get_report("experiment-r")
    assert selected.report_type == "full_research_report"
