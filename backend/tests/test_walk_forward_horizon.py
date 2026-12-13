from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from backend.app.research.models.ewma import EWMAVolatility
from backend.app.research.walk_forward.runner import (
    WalkForwardRunner,
    _update_gjr_variance,
)
from backend.app.research.walk_forward.splitter import WalkForwardSplitter
from backend.app.research.models.xgboost import XGBoostVolatility


def test_ewma_forecast_uses_observed_test_day_return_for_next_day_target() -> None:
    train_returns = [0.01, -0.02, 0.015, 0.005, -0.01]
    test_return = 0.04
    decay = 0.94

    train = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=len(train_returns), freq="B"),
            "asset_id": ["AAPL"] * len(train_returns),
            "return": train_returns,
            "target": [0.02] * len(train_returns),
        }
    )
    test = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2024-01-08")],
            "asset_id": ["AAPL"],
            "return": [test_return],
            "target": [0.03],
        }
    )

    result = WalkForwardRunner._predict_ewma(
        train_data=train,
        test_data=test,
        fold=SimpleNamespace(fold_id=1),
        decay=decay,
    )

    expected = EWMAVolatility(decay=decay).fit(
        pd.Series(train_returns + [test_return], dtype=float)
    ).forecast_volatility
    train_only = EWMAVolatility(decay=decay).fit(
        pd.Series(train_returns, dtype=float)
    ).forecast_volatility

    assert np.isclose(result.loc[0, "prediction"], expected)
    assert not np.isclose(result.loc[0, "prediction"], train_only)


def test_gjr_filter_updates_with_observed_return_without_refitting_parameters() -> None:
    fitted_parameters = SimpleNamespace(
        mu=0.001,
        omega=0.00001,
        alpha=0.08,
        gamma=0.12,
        beta=0.82,
    )
    previous_variance = 0.0004
    observed_return = -0.03
    residual = observed_return - fitted_parameters.mu
    expected = (
        fitted_parameters.omega
        + fitted_parameters.alpha * residual**2
        + fitted_parameters.gamma * residual**2
        + fitted_parameters.beta * previous_variance
    )

    actual = _update_gjr_variance(
        fitted_parameters,
        previous_variance,
        observed_return,
    )

    assert np.isclose(actual, expected)


def test_walk_forward_resumes_from_last_persisted_fold_without_recomputing() -> None:
    dataframe = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=7, freq="D"),
            "asset_id": ["BTCUSD"] * 7,
        }
    )
    runner = WalkForwardRunner(
        WalkForwardSplitter(train_size=3, test_size=1, step_size=1)
    )
    saved_checkpoints: list[pd.DataFrame] = []

    def interrupted_predict(train_data, test_data, fold):
        if fold.fold_id == 3:
            raise RuntimeError("simulated worker interruption")
        return test_data[["timestamp", "asset_id"]].assign(prediction=0.01)

    try:
        runner.run(
            dataframe,
            interrupted_predict,
            fold_checkpoint_callback=lambda completed, total, frame: saved_checkpoints.append(frame.copy()),
        )
    except RuntimeError as exc:
        assert str(exc) == "simulated worker interruption"
    else:
        raise AssertionError("Expected the simulated interruption.")

    assert saved_checkpoints
    checkpoint = saved_checkpoints[-1]
    assert checkpoint["fold_id"].nunique() == 2

    recomputed_folds: list[int] = []

    def resumed_predict(train_data, test_data, fold):
        recomputed_folds.append(fold.fold_id)
        return test_data[["timestamp", "asset_id"]].assign(prediction=0.01)

    result = runner.run(
        dataframe,
        resumed_predict,
        resume_predictions=checkpoint,
    )

    assert recomputed_folds == [3, 4]
    assert result.fold_count == 4
    assert result.prediction_count == 4
    assert sorted(result.predictions["fold_id"].unique().tolist()) == [1, 2, 3, 4]
    assert not result.predictions.duplicated(["timestamp", "asset_id"]).any()

def test_xgboost_zero_forecast_is_floored_using_training_target_scale() -> None:
    model = XGBoostVolatility()
    model._feature_columns = ("feature",)
    model._forecast_floor = 2e-8
    model._fitted = True
    model._model = SimpleNamespace(
        predict=lambda features: np.array([-1000.0, np.log(0.02)])
    )

    predictions = model.predict(pd.DataFrame({"feature": [1.0, 2.0]}))

    np.testing.assert_allclose(predictions, np.array([2e-8, 0.02]))
    assert np.all(predictions > 0)
