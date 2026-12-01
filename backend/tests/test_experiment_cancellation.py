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
