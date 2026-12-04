from __future__ import annotations

from threading import Event, Lock


class ExperimentCancelled(RuntimeError):
    """Raised when a user requests that an experiment stop."""


_lock = Lock()
_active: dict[str, Event] = {}


def begin_experiment(name: str) -> bool:
    with _lock:
        current = _active.get(name)
        if current is not None and not current.is_set():
            return False
        _active[name] = Event()
        return True


def get_cancel_check(name: str):
    with _lock:
        event = _active.get(name)
    if event is None:
        return lambda: True
    return event.is_set


def request_experiment_cancel(name: str) -> bool:
    with _lock:
        event = _active.get(name)
        if event is None:
            return False
        event.set()
        return True


def finish_experiment(name: str) -> None:
    with _lock:
        _active.pop(name, None)


def has_active_worker(name: str) -> bool:
    """Return whether this process still owns a worker for the experiment."""
    with _lock:
        return name in _active
