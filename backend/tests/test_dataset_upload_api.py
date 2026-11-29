from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.api.v1 import datasets as datasets_api
from backend.app.main import app


def test_upload_registers_valid_csv_dataset(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(datasets_api.storage, "save_dataset", saved.append)
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)

    csv = (
        "timestamp,asset_id,open,high,low,close,volume\n"
        "2025-01-02T09:15:00Z,NIFTY,100,105,99,103,1200\n"
        "2025-01-03T09:15:00Z,NIFTY,103,107,102,106,1400\n"
        "2025-01-02T09:15:00Z,BANKNIFTY,200,205,199,203,800\n"
    ).encode()

    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            data={"name": "test-market-data", "frequency": "daily"},
            files={"file": ("market.csv", csv, "text/csv")},
        )

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "test-market-data"
    assert body["source"] == "csv"
    assert body["row_count"] == 3
    assert body["assets"] == ["BANKNIFTY", "NIFTY"]
    assert len(body["fingerprint"]) == 64
    assert len(saved) == 1
    assert (tmp_path / f"{body['fingerprint']}.csv").is_file()


def test_upload_rejects_missing_required_columns(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)
    csv = b"timestamp,asset_id,close\n2025-01-02T09:15:00Z,NIFTY,103\n"

    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            data={"name": "invalid-data", "frequency": "daily"},
            files={"file": ("invalid.csv", csv, "text/csv")},
        )

    assert response.status_code == 422
    assert "missing_columns" in response.json()["detail"]


def test_upload_rejects_duplicate_asset_timestamps(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)
    csv = (
        "timestamp,asset_id,open,high,low,close,volume\n"
        "2025-01-02T09:15:00Z,NIFTY,100,105,99,103,1200\n"
        "2025-01-02T09:15:00Z,NIFTY,100,105,99,103,1200\n"
    ).encode()

    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            data={"name": "duplicate-data", "frequency": "daily"},
            files={"file": ("duplicate.csv", csv, "text/csv")},
        )

    assert response.status_code == 422
    assert "duplicate" in response.json()["detail"].lower()


def test_cors_allows_production_and_vercel_preview_origins():
    with TestClient(app) as client:
        for origin in (
            "https://avf-trpde.vercel.app",
            "https://avf-trpde-git-feature-preview-revanth6699.vercel.app",
        ):
            response = client.options(
                "/datasets/upload",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin
