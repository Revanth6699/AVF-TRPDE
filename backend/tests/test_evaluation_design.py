from backend.app.api.v1.experiments import _build_research_runner


def test_research_runner_exposes_explicit_daily_evaluation_step() -> None:
    runner = _build_research_runner(
        {"train_size": 536, "test_size": 1, "step_size": 1},
        observation_count=5_364,
    )
    assert runner.splitter.step_size == 1
    assert runner.splitter.test_size == 1


def test_research_runner_default_stride_respects_fold_budget() -> None:
    runner = _build_research_runner(
        {"train_size": 536, "test_size": 1, "max_walk_forward_folds": 1_000},
        observation_count=5_364,
    )
    assert runner.splitter.step_size == 5
