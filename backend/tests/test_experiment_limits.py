from __future__ import annotations

import pandas as pd

from backend.app.api.v1.experiments import _build_research_runner


def test_default_walk_forward_budget_is_increased_for_large_datasets() -> None:
    runner = _build_research_runner({}, observation_count=3_000)
    assert runner.splitter.step_size == 3


def test_walk_forward_budget_accepts_more_than_previous_5000_fold_limit() -> None:
    runner = _build_research_runner(
        {"max_walk_forward_folds": 6_000},
        observation_count=7_000,
    )
    folds = runner.splitter.split(
        pd.DataFrame(
            {"timestamp": pd.date_range("2000-01-01", periods=7_000, freq="D")}
        )
    )
    assert len(folds) > 2_500
    assert len(folds) <= 6_000
