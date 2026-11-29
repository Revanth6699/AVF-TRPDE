from __future__ import annotations

import hashlib

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1 import datasets as datasets_api
from backend.app.main import app
from backend.app.research.integration import dataset_resolver


@pytest.fixture(autouse=True)
def configure_test_upload_token(monkeypatch):
    monkeypatch.setattr(datasets_api, "DATASET_UPLOAD_TOKEN", "test-token")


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
            headers={"X-Dataset-Upload-Token": "test-token"},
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
            headers={"X-Dataset-Upload-Token": "test-token"},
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
            headers={"X-Dataset-Upload-Token": "test-token"},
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
                    "Access-Control-Request-Headers": "content-type,x-dataset-upload-token",
                },
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin



def test_uploaded_intraday_dataset_resolves_into_research_observations(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(datasets_api.storage, "save_dataset", saved.append)
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(dataset_resolver, "UPLOAD_DIR", tmp_path)

    rows = ["timestamp,asset_id,open,high,low,close,volume"]
    prices = [
        ("2025-01-02T09:15:00Z", 100.0),
        ("2025-01-02T09:20:00Z", 101.0),
        ("2025-01-03T09:15:00Z", 101.0),
        ("2025-01-03T09:20:00Z", 102.0),
        ("2025-01-06T09:15:00Z", 102.0),
        ("2025-01-06T09:20:00Z", 101.5),
    ]
    for timestamp, close in prices:
        rows.append(f"{timestamp},NIFTY,{close},{close + 1},{close - 1},{close},1000")
    csv = ("\n".join(rows) + "\n").encode()

    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            headers={"X-Dataset-Upload-Token": "test-token"},
            data={"name": "intraday-research", "frequency": "intraday"},
            files={"file": ("intraday.csv", csv, "text/csv")},
        )

    assert response.status_code == 201
    research = dataset_resolver.resolve_research_dataset(saved[0])
    assert not research.empty
    assert {"return", "realized_volatility", "target", "target_timestamp"}.issubset(research.columns)



def test_daily_upload_pairs_with_matching_intraday_upload(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(datasets_api.storage, "save_dataset", saved.append)
    monkeypatch.setattr(datasets_api.storage, "list_datasets", lambda: saved)
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(dataset_resolver, "UPLOAD_DIR", tmp_path)

    daily_rows = ["timestamp,asset_id,open,high,low,close,volume"]
    intraday_rows = ["timestamp,asset_id,open,high,low,close,volume"]
    sessions = [
        ("2025-01-02", 100.0),
        ("2025-01-03", 101.0),
        ("2025-01-06", 102.0),
    ]
    for day, close in sessions:
        daily_rows.append(f"{day}T00:00:00Z,NIFTY,{close},{close + 1},{close - 1},{close},1000")
        intraday_rows.append(f"{day}T09:15:00Z,NIFTY,{close},{close + 0.5},{close - 0.5},{close},400")
        intraday_rows.append(f"{day}T09:20:00Z,NIFTY,{close},{close + 1},{close - 0.5},{close + 0.5},600")

    with TestClient(app) as client:
        daily_response = client.post(
            "/datasets/upload",
            headers={"X-Dataset-Upload-Token": "test-token"},
            data={"name": "nifty-daily", "frequency": "daily"},
            files={"file": ("daily.csv", ("\n".join(daily_rows) + "\n").encode(), "text/csv")},
        )
        intraday_response = client.post(
            "/datasets/upload",
            headers={"X-Dataset-Upload-Token": "test-token"},
            data={"name": "nifty-intraday", "frequency": "intraday"},
            files={"file": ("intraday.csv", ("\n".join(intraday_rows) + "\n").encode(), "text/csv")},
        )

    assert daily_response.status_code == 201
    assert intraday_response.status_code == 201
    research = dataset_resolver.resolve_research_dataset(saved[0])
    assert not research.empty
    assert research["realized_volatility"].notna().all()



def test_duplicate_registration_does_not_delete_existing_uploaded_file(monkeypatch, tmp_path):
    csv = (
        "timestamp,asset_id,open,high,low,close,volume\n"
        "2025-01-02T09:15:00Z,NIFTY,100,105,99,103,1200\n"
    ).encode()
    fingerprint = hashlib.sha256(csv).hexdigest()
    existing_file = tmp_path / f"{fingerprint}.csv"
    existing_file.write_bytes(csv)

    def reject_duplicate(_record):
        raise datasets_api.RecordExistsError("Dataset already exists.")

    monkeypatch.setattr(datasets_api.storage, "save_dataset", reject_duplicate)
    monkeypatch.setattr(datasets_api, "UPLOAD_DIR", tmp_path)

    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            headers={"X-Dataset-Upload-Token": "test-token"},
            data={"name": "existing-dataset", "frequency": "intraday"},
            files={"file": ("market.csv", csv, "text/csv")},
        )

    assert response.status_code == 409
    assert existing_file.read_bytes() == csv



def test_upload_requires_configured_server_token(monkeypatch):
    monkeypatch.setattr(datasets_api, "DATASET_UPLOAD_TOKEN", "")
    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            data={"name": "blocked", "frequency": "intraday"},
            files={"file": ("market.csv", b"timestamp,asset_id,open,high,low,close,volume\n", "text/csv")},
        )
    assert response.status_code == 503


def test_upload_rejects_invalid_access_token(monkeypatch):
    with TestClient(app) as client:
        response = client.post(
            "/datasets/upload",
            headers={"X-Dataset-Upload-Token": "wrong-token"},
            data={"name": "blocked", "frequency": "intraday"},
            files={"file": ("market.csv", b"timestamp,asset_id,open,high,low,close,volume\n", "text/csv")},
        )
    assert response.status_code == 401
