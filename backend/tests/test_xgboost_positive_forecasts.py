import numpy as np
import pandas as pd

from backend.app.research.models.xgboost import (
    XGBoostConfig,
    XGBoostVolatility,
)
from backend.app.research.regime_models.regime_xgboost import RegimeXGBoost


def _sample_data(size: int = 48):
    rng = np.random.default_rng(17)
    features = pd.DataFrame(
        {
            "return_lag_1": rng.normal(0.0, 0.01, size),
            "rolling_volatility": rng.uniform(0.001, 0.03, size),
            "regime_probability_0": np.tile([0.8, 0.2], size // 2),
            "regime_probability_1": np.tile([0.2, 0.8], size // 2),
        }
    )
    target = pd.Series(
        np.maximum(
            0.0005,
            0.008 + 0.3 * features["rolling_volatility"].to_numpy()
            + rng.normal(0.0, 0.001, size),
        )
    )
    return features, target


def test_xgboost_log_target_produces_finite_positive_forecasts():
    features, target = _sample_data()
    model = XGBoostVolatility(
        XGBoostConfig(n_estimators=12, max_depth=2, random_state=17)
    )

    model.fit(features, target)
    forecasts = model.predict(features)

    assert np.isfinite(forecasts).all()
    assert (forecasts > 0).all()


def test_negative_raw_log_prediction_is_valid_after_inverse_transform(monkeypatch):
    features, target = _sample_data()
    model = XGBoostVolatility(
        XGBoostConfig(n_estimators=4, max_depth=2, random_state=17)
    )
    model.fit(features, target)

    monkeypatch.setattr(
        model.model,
        "predict",
        lambda matrix: np.full(len(matrix), -2.0),
    )

    forecasts = model.predict(features)

    assert np.allclose(forecasts, np.exp(-2.0))
    assert (forecasts > 0).all()


def test_regime_xgboost_prediction_path_returns_positive_forecasts():
    features, target = _sample_data()
    model = RegimeXGBoost(
        XGBoostConfig(n_estimators=12, max_depth=2, random_state=17)
    )

    model.fit(
        features,
        target,
        regime_columns=(
            "regime_probability_0",
            "regime_probability_1",
        ),
        feature_columns=("return_lag_1", "rolling_volatility"),
    )
    forecasts = model.predict(features)

    assert len(forecasts) == len(features)
    assert np.isfinite(forecasts).all()
    assert (forecasts > 0).all()

def test_xgboost_floor_uses_training_fold_lower_tail_only(monkeypatch):
    features, target = _sample_data()
    model = XGBoostVolatility(
        XGBoostConfig(n_estimators=4, max_depth=2, random_state=17)
    )

    model.fit(features, target)
    expected_floor = float(np.quantile(target.to_numpy(), 0.01))
    assert np.isclose(model._forecast_floor, expected_floor)

    monkeypatch.setattr(
        model.model,
        "predict",
        lambda matrix: np.full(len(matrix), -100.0),
    )
    forecasts = model.predict(features)

    assert np.allclose(forecasts, expected_floor)
    assert np.isfinite(forecasts).all()

