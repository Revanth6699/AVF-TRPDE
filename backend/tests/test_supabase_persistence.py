from __future__ import annotations

import json

import pytest

from backend.app.storage import StorageError, SupabaseDuckDBStorage


class FakeResponse:
    def __init__(self, payload=None, content=b"") -> None:
        self.status_code = 200
        self._payload = payload if payload is not None else []
        self.content = content
        self.text = ""

    def json(self):
        return self._payload


def test_supabase_storage_restores_dataset_experiment_results_and_reports(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-secret")

    tables = {
        "avf_datasets": [],
        "avf_experiments": [],
        "avf_results": [],
        "avf_reports": [],
    }
    objects: dict[str, bytes] = {}

    def fake_request(method, url, headers=None, params=None, json=None, data=None, **kwargs):
        table = url.rsplit("/", 1)[-1]
        if "/storage/v1/object/" in url:
            object_path = url.split("/storage/v1/object/avf-datasets/", 1)[1]
            if method == "POST":
                objects[object_path] = data
                return FakeResponse([])
            return FakeResponse([], objects[object_path])
        rows = tables[table]
        if method == "GET":
            return FakeResponse(list(rows))
        if method == "POST":
            payload = json
            if table == "avf_datasets":
                keys = ("name",)
            elif table == "avf_experiments":
                keys = ("name",)
            elif table == "avf_results":
                keys = ("result_type", "experiment_name", "result_key")
            else:
                keys = ("experiment_name", "report_type")
            existing = next((row for row in rows if all(row.get(key) == payload.get(key) for key in keys)), None)
            if existing is None:
                rows.append(dict(payload))
                return FakeResponse([dict(payload)])
            if "resolution=merge-duplicates" in (headers or {}).get("Prefer", ""):
                existing.update(payload)
            return FakeResponse([])
        raise AssertionError(f"Unexpected request: {method} {url}")

    monkeypatch.setattr("backend.app.storage.requests.request", fake_request)

    first = SupabaseDuckDBStorage(tmp_path / "first.duckdb")
    dataset_file = b"timestamp,asset_id,open,high,low,close,volume\n"
    first.upload_dataset_file("fingerprint-1", ".csv", dataset_file)
    first.upload_experiment_artifact("experiment-1", "metadata.json", b'{"evaluation": {}}')
    first.save_dataset({
        "name": "dataset-1", "source": "csv", "frequency": "daily",
        "assets": ["BTCUSDT"], "start_timestamp": "2026-01-01",
        "end_timestamp": "2026-01-02", "row_count": 1,
        "fingerprint": "fingerprint-1", "status": "registered",
    })
    first.save_experiment({
        "name": "experiment-1", "description": "", "models": ["EWMA"],
        "metrics": ["MAE"], "risk_measures": [], "parameters": {},
        "metadata": {}, "status": "configured",
    })
    first.save_portfolio({
        "experiment_name": "experiment-1", "dataset_name": "dataset-1",
        "strategy": "static", "positions": [], "return_series": [],
        "performance": {}, "observation_count": 0, "asset_count": 1,
        "status": "completed",
    })
    first.save_forecast({
        "experiment_name": "experiment-1", "dataset_name": "dataset-1",
        "model": "EWMA", "forecasts": [], "observation_count": 0,
        "asset_count": 1, "status": "completed",
    })
    first.save_risk({
        "experiment_name": "experiment-1", "dataset_name": "dataset-1",
        "model": "EWMA", "risk_points": [], "observation_count": 0,
        "asset_count": 1, "status": "completed",
    })
    first.save_stress_result({
        "experiment_name": "experiment-1", "strategy": "static",
        "results": [], "summary": {"valid_scenario_count": 0},
        "status": "completed",
    })
    first.update_experiment_execution(
        "experiment-1", "completed", {"prediction_rows": 12},
    )
    first.save_report({
        "experiment_name": "experiment-1", "dataset_name": "dataset-1",
        "report_type": "summary", "generated_at": "2026-01-02T00:00:00+00:00",
        "sections": [{"title": "Evidence", "content": "persisted", "metrics": {}}],
        "status": "completed",
    })

    recovered = SupabaseDuckDBStorage(tmp_path / "replacement.duckdb")
    assert recovered.list_datasets()[0]["name"] == "dataset-1"

    # Simulate an empty/stale process-local cache while the Supabase row remains.
    connection = recovered._connect()
    try:
        connection.execute("DELETE FROM datasets")
    finally:
        connection.close()
    remote_datasets = recovered.list_datasets()
    assert len(remote_datasets) == 1
    assert remote_datasets[0]["name"] == "dataset-1"
    assert recovered.get_dataset("dataset-1")["fingerprint"] == "fingerprint-1"

    assert recovered.list_experiments()[0]["name"] == "experiment-1"
    assert recovered.list_forecasts("experiment-1")[0]["model"] == "EWMA"
    assert recovered.list_risks("experiment-1")[0]["model"] == "EWMA"
    assert recovered.list_portfolios("experiment-1")[0]["strategy"] == "static"
    assert recovered.list_stress_results("experiment-1")[0]["strategy"] == "static"
    # A worker can update Supabase while this API process retains stale DuckDB state.
    # Force the local cache backwards and verify reads still use the remote record.
    connection = recovered._connect()
    try:
        connection.execute("UPDATE experiments SET status = 'failed' WHERE name = 'experiment-1'")
    finally:
        connection.close()
    remote_record = tables["avf_experiments"][0]["record"]
    remote_record["status"] = "completed"
    assert recovered.get_experiment("experiment-1")["status"] == "completed"
    assert recovered.list_experiments()[0]["status"] == "completed"

    recovered.update_experiment_execution(
        "experiment-1", "completed", {"prediction_rows": 12, "source": "remote"},
    )
    recovered_experiment = recovered.get_experiment("experiment-1")
    assert recovered_experiment["status"] == "completed"
    assert recovered_experiment["execution_result"] == {
        "prediction_rows": 12, "source": "remote",
    }
    assert recovered.get_report("experiment-1", "summary")["status"] == "completed"
    assert recovered.download_experiment_artifact("experiment-1", "metadata.json") == b'{"evaluation": {}}'
    assert recovered.materialize_dataset_file("fingerprint-1", ".csv").read_bytes() == dataset_file



def test_render_refuses_to_start_without_supabase(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    with pytest.raises(StorageError, match="Supabase persistence is required on Render"):
        SupabaseDuckDBStorage(tmp_path / "missing-config.duckdb")
