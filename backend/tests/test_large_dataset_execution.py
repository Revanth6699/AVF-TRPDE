import numpy as np
import pandas as pd

from backend.app.api.v1.experiments import _build_research_runner
from backend.app.research.walk_forward.runner import WalkForwardRunner
from backend.app.research.walk_forward.splitter import WalkForwardSplitter


def test_large_dataset_uses_bounded_automatic_walk_forward_folds():
    runner = _build_research_runner({}, observation_count=70_153)

    assert runner.splitter.train_size == 2_000
    assert runner.splitter.step_size > 1

    timestamps = pd.date_range("2018-01-01", periods=70_153, freq="h")
    frame = pd.DataFrame({"timestamp": timestamps, "asset_id": "BTCUSD"})
    folds = runner.splitter.split(frame)

    assert len(folds) <= 250
    assert folds[0].train_end < folds[0].test_start
    assert folds[-1].test_end <= timestamps[-1]


def test_explicit_walk_forward_step_size_is_preserved():
    runner = _build_research_runner(
        {"train_size": 100, "step_size": 7},
        observation_count=10_000,
    )

    assert runner.splitter.train_size == 100
    assert runner.splitter.step_size == 7


def test_automatic_walk_forward_stride_keeps_small_datasets_dense():
    runner = _build_research_runner({}, observation_count=150)

    assert runner.splitter.train_size == 120
    assert runner.splitter.step_size == 1


def test_optimized_fold_slicing_preserves_chronological_predictions():
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=40, freq="h"),
        "asset_id": ["BTCUSD"] * 40,
        "return": np.linspace(-0.01, 0.01, 40),
    })
    runner = WalkForwardRunner(
        WalkForwardSplitter(train_size=10, test_size=1, step_size=5)
    )

    result = runner.run(
        frame,
        lambda train, test, fold: test[["timestamp", "asset_id"]].assign(
            prediction=0.01
        ),
    )

    assert result.fold_count == 6
    assert result.prediction_count == 6
    assert result.predictions["timestamp"].is_monotonic_increasing
