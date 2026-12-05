from backend.app.experiments.cancellation import (
    begin_experiment,
    finish_experiment,
    get_cancel_check,
    request_experiment_cancel,
)


def test_experiment_can_be_cancelled_and_released():
    name = "cancel-test"
    assert begin_experiment(name) is True
    assert begin_experiment(name) is False
    check = get_cancel_check(name)
    assert check() is False
    assert request_experiment_cancel(name) is True
    assert check() is True
    finish_experiment(name)
    assert begin_experiment(name) is True
    finish_experiment(name)


def test_cancel_missing_worker_is_safe():
    assert request_experiment_cancel("not-running") is False



def test_stale_running_experiment_is_reconciled(monkeypatch):
    from backend.app.api.v1 import experiments as experiments_api

    record = {"name": "stale-run", "status": "running"}
    refreshed = {
        **record,
        "status": "cancelled",
        "execution_result": {
            "message": "No active durable job exists for this execution; stale status was reconciled."
        },
    }
    updates = []

    monkeypatch.setattr(experiments_api, "get_active_job", lambda name: None)
    monkeypatch.setattr(experiments_api, "get_latest_job", lambda name: None)
    monkeypatch.setattr(
        experiments_api.storage,
        "update_experiment_execution",
        lambda name, status, payload: updates.append((name, status, payload)),
    )
    monkeypatch.setattr(
        experiments_api.storage,
        "get_experiment",
        lambda name: refreshed,
    )

    result = experiments_api._reconcile_stale_cancellation(record)

    assert result["status"] == "cancelled"
    assert updates and updates[0][0:2] == ("stale-run", "cancelled")
    assert "No active durable job" in updates[0][2]["message"]


def test_active_running_experiment_is_not_reconciled(monkeypatch):
    from backend.app.api.v1 import experiments as experiments_api

    record = {"name": "active-run", "status": "running"}

    monkeypatch.setattr(experiments_api, "get_active_job", lambda name: {"status": "running", "worker_id": "worker-1"})
    monkeypatch.setattr(
        experiments_api.storage,
        "update_experiment_execution",
        lambda *args: (_ for _ in ()).throw(AssertionError("active run must not be changed")),
    )

    assert experiments_api._reconcile_stale_cancellation(record) is record
