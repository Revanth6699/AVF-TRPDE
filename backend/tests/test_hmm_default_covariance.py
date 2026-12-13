from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.research.regimes.hmm import (
    HMMConfig,
    HMMRegimeDetector,
)


def test_default_hmm_uses_stable_diagonal_covariance_and_filters() -> None:
    rng = np.random.default_rng(42)
    observations = np.vstack(
        [
            rng.normal(loc=(-1.5, -1.0, -0.5), scale=0.35, size=(250, 3)),
            rng.normal(loc=(0.0, 0.5, 1.0), scale=0.35, size=(250, 3)),
            rng.normal(loc=(1.5, -0.5, 0.25), scale=0.35, size=(250, 3)),
        ]
    )
    frame = pd.DataFrame(
        observations,
        columns=("return", "realized_volatility", "range"),
    )

    config = HMMConfig(n_components=3)
    assert config.covariance_type == "diag"

    detector = HMMRegimeDetector(config).fit(frame)
    probabilities = detector.training_filter_probabilities
    covariances = np.asarray(detector.model.covars_, dtype=float)
    variances = (
        np.diagonal(covariances, axis1=1, axis2=2)
        if covariances.ndim == 3
        else covariances
    )

    assert detector.model.covariance_type == "diag"
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    assert np.isfinite(variances).all()
    assert (variances > 0.0).all()
