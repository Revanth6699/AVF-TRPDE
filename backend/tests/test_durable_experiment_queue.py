from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from backend.app.experiments import durable_queue
from backend.app.api.v1 import experiments as experiments_api


def test_queue_requires_both_supabase_secrets(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "secret")
    with pytest.raises(durable_queue.DurableQueueError, match="requires SUPABASE_URL"):
        durable_queue.enqueue_job("demo")


def test_enqueue_job_uses_durable_rpc(monkeypatch):
    calls = []

    def fake_rpc(name, payload):
        calls.append((name, payload))
        return [{"id": "7c91e8b8-7d84-4b10-ae55-5f4c63a5d7af", "status": "queued"}]

    monkeypatch.setattr(durable_queue, "_rpc", fake_rpc)
    job = durable_queue.enqueue_job("btc-baseline")

    assert job["status"] == "queued"
    assert calls == [("enqueue_avf_job", {"p_experiment_name": "btc-baseline"})]


def test_claim_and_finish_use_worker_lease_identity(monkeypatch):
    calls = []

    def fake_rpc(name, payload):
        calls.append((name, payload))
        if name == "claim_avf_job":
            return [{"id": "7c91e8b8-7d84-4b10-ae55-5f4c63a5d7af", "worker_id": "worker-a"}]
        return True

    monkeypatch.setattr(durable_queue, "_rpc", fake_rpc)
    claimed = durable_queue.claim_job("worker-a", 120)
    assert claimed["worker_id"] == "worker-a"
    assert durable_queue.heartbeat(claimed["id"], "worker-a", 120) is True
    assert durable_queue.finish_job(claimed["id"], "worker-a", "completed") is True

    assert [call[0] for call in calls] == [
        "claim_avf_job",
        "heartbeat_avf_job",
        "finish_avf_job",
    ]
    assert calls[-1][1]["p_worker_id"] == "worker-a"
    assert calls[-1][1]["p_status"] == "completed"


def test_model_checkpoint_round_trip(monkeypatch):
    objects = {}

    def upload(experiment_name, filename, payload):
        objects[(experiment_name, filename)] = payload
        return filename

    def download(experiment_name, filename):
        key = (experiment_name, filename)
        if key not in objects:
            from backend.app.storage import RecordNotFoundError
            raise RecordNotFoundError(filename)
        return objects[key]

    monkeypatch.setattr(experiments_api.storage, "upload_experiment_artifact", upload)
    monkeypatch.setattr(experiments_api.storage, "download_experiment_artifact", download)

    predictions = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=3, freq="D"),
        "asset_id": ["BTCUSDT"] * 3,
        "prediction": [0.1, 0.2, 0.3],
    })
    result = {"fold_count": 3, "prediction_count": 3}
    identity = "a" * 64

    experiments_api._save_model_checkpoint(
        "checkpoint-test", identity, "EWMA", predictions, result, lambda: False
    )
    loaded = experiments_api._load_model_checkpoint(
        "checkpoint-test", identity, "EWMA"
    )

    assert loaded is not None
    loaded_predictions, loaded_result = loaded
    pd.testing.assert_frame_equal(loaded_predictions, predictions)
    assert loaded_result == result


def test_checkpoint_identity_changes_with_dataset_or_parameters():
    experiment = SimpleNamespace(
        name="baseline",
        models=["EWMA"],
        metrics=["MAE"],
        risk_measures=[],
        parameters={"train_size": 100},
        metadata={},
    )
    base = experiments_api._checkpoint_identity(
        experiment, {"fingerprint": "dataset-a"}
    )
    changed_dataset = experiments_api._checkpoint_identity(
        experiment, {"fingerprint": "dataset-b"}
    )
    experiment.parameters = {"train_size": 101}
    changed_parameters = experiments_api._checkpoint_identity(
        experiment, {"fingerprint": "dataset-a"}
    )

    assert base != changed_dataset
    assert base != changed_parameters



def test_background_worker_drains_queue_until_stopped(monkeypatch):
    from threading import Event
    from backend.app.workers import experiment_worker

    stop = Event()
    claimed = [
        {
            "id": "7c91e8b8-7d84-4b10-ae55-5f4c63a5d7af",
            "experiment_name": "btc-baseline",
            "attempts": 1,
        }
    ]
    processed = []

    def fake_claim(worker_id, lease_seconds):
        return claimed.pop(0) if claimed else None

    def fake_execute(job):
        processed.append(job["experiment_name"])
        stop.set()

    monkeypatch.setattr(experiment_worker, "claim_job", fake_claim)
    monkeypatch.setattr(experiment_worker, "_execute", fake_execute)
    monkeypatch.setenv("AVF_WORKER_IDLE_SECONDS", "5")

    experiment_worker.run_forever(stop)

    assert processed == ["btc-baseline"]


def test_background_worker_requires_supabase_and_respects_disable(monkeypatch):
    from backend.app.workers import experiment_worker

    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.setenv("AVF_INLINE_WORKER_ENABLED", "true")
    assert experiment_worker.start_background_worker() is False

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-secret")
    monkeypatch.setenv("AVF_INLINE_WORKER_ENABLED", "false")
    assert experiment_worker.start_background_worker() is False
