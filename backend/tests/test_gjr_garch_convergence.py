from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.research.models import gjr_garch


class _FitResult:
    def __init__(self, convergence_flag: int, message: str = "test status") -> None:
        self.convergence_flag = convergence_flag
        self.optimization_result = type("OptimizerResult", (), {"message": message})()


class _FakeModel:
    def __init__(self, results: list[_FitResult]) -> None:
        self.results = results
        self.calls: list[dict] = []

    def fit(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


def test_gjr_garch_retries_after_optimizer_line_search_failure(monkeypatch) -> None:
    fake_model = _FakeModel([_FitResult(8, "positive directional derivative"), _FitResult(0)])

    monkeypatch.setattr(gjr_garch, "arch_model", lambda *args, **kwargs: fake_model)

    model = gjr_garch.GJRGARCH()
    returns = pd.Series(np.linspace(-0.002, 0.002, 500))

    assert model.fit(returns) is model
    assert len(fake_model.calls) == 2
    assert "starting_values" not in fake_model.calls[0]
    assert np.allclose(fake_model.calls[1]["starting_values"], [returns.mul(100).mean(), max(np.var(returns.mul(100), ddof=1) * 0.025, 1e-10), 0.05, 0.04, 0.88])


def test_gjr_garch_uses_relaxed_final_retry_after_line_search_failures(monkeypatch) -> None:
    fake_model = _FakeModel(
        [
            _FitResult(8, "line search failed"),
            _FitResult(8, "line search failed again"),
            _FitResult(8, "third start failed"),
            _FitResult(0, "converged"),
        ]
    )
    monkeypatch.setattr(gjr_garch, "arch_model", lambda *args, **kwargs: fake_model)

    model = gjr_garch.GJRGARCH()
    returns = pd.Series(np.linspace(-0.002, 0.002, 500))

    assert model.fit(returns) is model
    assert len(fake_model.calls) == 4
    assert np.allclose(
        fake_model.calls[3]["starting_values"],
        [returns.mul(100).mean(), max(np.var(returns.mul(100), ddof=1) * 0.01, 1e-10), 0.04, 0.08, 0.82],
    )
    assert fake_model.calls[3]["options"] == {"maxiter": 10_000, "ftol": 1e-6}


def test_gjr_garch_reports_all_failed_optimizer_attempts(monkeypatch) -> None:
    fake_model = _FakeModel(
        [
            _FitResult(8, "line search failed"),
            _FitResult(8, "line search failed again"),
            _FitResult(9, "iteration limit reached"),
            _FitResult(8, "final retry failed"),
        ]
    )
    monkeypatch.setattr(gjr_garch, "arch_model", lambda *args, **kwargs: fake_model)

    model = gjr_garch.GJRGARCH()
    returns = pd.Series(np.linspace(-0.002, 0.002, 500))

    try:
        model.fit(returns)
    except gjr_garch.GJRGARCHError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected GJR-GARCH fitting to fail after all retries")

    assert "after 4 deterministic attempts" in message
    assert "line search failed" in message
    assert "iteration limit reached" in message
    assert "final retry failed" in message
