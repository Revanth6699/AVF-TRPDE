from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.app.research.regimes.hmm import HMMConfig, HMMError, HMMRegimeDetector


def test_training_filter_probabilities_require_a_fitted_model() -> None:
    detector = HMMRegimeDetector(HMMConfig(n_components=2, covariance_type="diag"))

    with pytest.raises(HMMError, match="has not been fitted"):
        _ = detector.training_filter_probabilities


def test_fit_caches_training_filter_probabilities_and_returns_a_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = pd.DataFrame(
        np.random.default_rng(42).normal(size=(240, 3)),
        columns=["return", "realized_volatility", "range"],
    )
    detector = HMMRegimeDetector(
        HMMConfig(
            n_components=2,
            covariance_type="diag",
            n_iter=100,
            random_state=42,
        )
    )
    calls = 0
    original_filter = detector._filter_probabilities

    def counted_filter(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_filter(*args, **kwargs)

    monkeypatch.setattr(detector, "_filter_probabilities", counted_filter)
    detector.fit(observations)

    assert calls == 1
    cached = detector.training_filter_probabilities
    assert cached.shape == (len(observations), 2)

    cached[0, 0] = 999.0
    assert detector.training_filter_probabilities[0, 0] != 999.0
    assert calls == 1


def test_fit_result_reuses_training_filter_instead_of_filtering_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observations = pd.DataFrame(
        np.random.default_rng(7).normal(size=(240, 3)),
        columns=["return", "realized_volatility", "range"],
    )
    detector = HMMRegimeDetector(
        HMMConfig(
            n_components=2,
            covariance_type="diag",
            n_iter=100,
            random_state=7,
        )
    )
    calls = 0
    original_filter = detector._filter_probabilities

    def counted_filter(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_filter(*args, **kwargs)

    monkeypatch.setattr(detector, "_filter_probabilities", counted_filter)
    result = detector.fit_result(observations)

    assert calls == 1
    assert result.probabilities.shape == (len(observations), 2)
