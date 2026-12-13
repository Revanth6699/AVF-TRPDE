from __future__ import annotations

import numpy as np

from backend.app.research.regimes.hmm import (
    HMMConfig,
    HMMRegimeDetector,
)


def test_full_covariance_regularization_handles_scale_dependent_roundoff() -> None:
    detector = HMMRegimeDetector(
        HMMConfig(
            n_components=2,
            covariance_type="full",
            min_covar=1e-6,
        )
    )

    # A nearly singular covariance at a large scale can lose the small
    # positive eigenvalue again when reconstructed in floating point.
    detector._model._covars_ = np.asarray(
        [
            [
                [1e12, 1e12],
                [1e12, 1e12],
            ],
            [
                [1.0, 1.0],
                [1.0, 1.0],
            ],
        ],
        dtype=float,
    )

    detector._regularize_fitted_covariances()
    covariances = np.asarray(detector._model.covars_, dtype=float)

    assert covariances.shape == (2, 2, 2)
    for covariance in covariances:
        assert np.isfinite(covariance).all()
        assert np.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-8)
        assert np.linalg.eigvalsh(covariance).min() > 0.0
        np.linalg.cholesky(covariance)
