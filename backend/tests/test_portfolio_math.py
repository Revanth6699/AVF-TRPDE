from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.app.portfolio.constraints import (
    apply_turnover_limit,
    calculate_turnover,
)
from backend.app.portfolio.costs import build_cost_analysis
from backend.app.portfolio.engine import (
    execute_portfolio,
    infer_periods_per_year,
    periods_per_year_for_frequency,
)
from backend.app.api.v1.portfolios import _comparison_risk_metrics
from backend.app.schemas.portfolio import PortfolioComparisonItem
from backend.app.portfolio.portfolio import (
    PortfolioError,
    calculate_performance,
    calculate_portfolio_returns,
    create_buy_and_hold_weights,
)


def test_performance_uses_arithmetic_excess_returns_and_initial_capital_drawdown() -> None:
    returns = np.array([-0.10, 0.20, 0.05])
    result = calculate_performance(
        pd.Series(returns),
        risk_free_rate=0.0,
        periods_per_year=252,
    )

    expected_total = float(np.prod(1.0 + returns) - 1.0)
    expected_annualized = float(np.prod(1.0 + returns) ** (252 / 3) - 1.0)
    expected_volatility = float(np.std(returns, ddof=1) * np.sqrt(252))
    expected_sharpe = float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252))
    downside = np.minimum(returns, 0.0)
    periodic_downside = float(np.sqrt(np.mean(np.square(downside))))
    expected_sortino = float(np.mean(returns) / periodic_downside * np.sqrt(252))

    assert result.total_return == pytest.approx(expected_total)
    assert result.annualized_return == pytest.approx(expected_annualized)
    assert result.annualized_volatility == pytest.approx(expected_volatility)
    assert result.sharpe_ratio == pytest.approx(expected_sharpe)
    assert result.downside_deviation == pytest.approx(periodic_downside * np.sqrt(252))
    assert result.sortino_ratio == pytest.approx(expected_sortino)
    assert result.max_drawdown == pytest.approx(-0.10)
    assert result.calmar_ratio == pytest.approx(expected_annualized / 0.10)


def test_performance_rejects_single_observation() -> None:
    with pytest.raises(PortfolioError, match="At least two"):
        calculate_performance(pd.Series([0.01]))


def test_portfolio_returns_apply_pre_return_weights_to_simple_returns() -> None:
    returns = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
            ],
            "asset_id": ["AAA", "BBB", "AAA", "BBB"],
            "return": [0.01, 0.02, -0.01, 0.03],
        }
    )
    weights = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
            ],
            "asset_id": ["AAA", "BBB", "AAA", "BBB"],
            "weight": [0.6, 0.4, 0.6, 0.4],
        }
    )

    result = calculate_portfolio_returns(returns, weights)
    np.testing.assert_allclose(
        result.portfolio_returns["portfolio_return"].to_numpy(),
        [0.014, 0.006],
    )
    np.testing.assert_allclose(
        result.portfolio_returns["gross_exposure"].to_numpy(),
        [1.0, 1.0],
    )


def test_undefined_zero_denominator_ratios_are_not_reported_as_zero() -> None:
    result = calculate_performance(pd.Series([0.01, 0.01, 0.01]))
    assert result.sharpe_ratio is None
    assert result.sortino_ratio is None
    assert result.calmar_ratio is None


def test_portfolio_return_calculation_rejects_partial_asset_panels() -> None:
    returns = pd.DataFrame(
        {
            "timestamp": ["2024-01-01", "2024-01-01"],
            "asset_id": ["AAA", "BBB"],
            "return": [0.01, -0.02],
        }
    )
    weights = pd.DataFrame(
        {
            "timestamp": ["2024-01-01"],
            "asset_id": ["AAA"],
            "weight": [1.0],
        }
    )

    with pytest.raises(PortfolioError, match="same timestamp/asset keys"):
        calculate_portfolio_returns(returns, weights)


def test_buy_and_hold_weights_drift_without_rebalancing() -> None:
    returns = pd.DataFrame(
        {
            "timestamp": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
            ],
            "asset_id": ["AAA", "BBB", "AAA", "BBB"],
            "return": [0.10, 0.00, 0.00, 0.00],
        }
    )

    weights = create_buy_and_hold_weights(
        returns,
        {"AAA": 0.5, "BBB": 0.5},
    )
    day_one = weights.loc[weights["timestamp"] == pd.Timestamp("2024-01-01")]
    day_two = weights.loc[weights["timestamp"] == pd.Timestamp("2024-01-02")]

    assert day_one.set_index("asset_id")["weight"].to_dict() == {
        "AAA": pytest.approx(0.5),
        "BBB": pytest.approx(0.5),
    }
    assert day_two.set_index("asset_id")["weight"]["AAA"] == pytest.approx(0.55 / 1.05)
    assert day_two.set_index("asset_id")["weight"]["BBB"] == pytest.approx(0.50 / 1.05)


def test_turnover_limit_counts_full_liquidations_and_new_positions() -> None:
    current = pd.DataFrame(
        {
            "timestamp": ["2024-01-02"],
            "asset_id": ["BBB"],
            "target_weight": [0.5],
        }
    )
    previous = pd.DataFrame(
        {
            "asset_id": ["AAA"],
            "target_weight": [0.5],
        }
    )

    constrained = apply_turnover_limit(
        current,
        previous,
        max_turnover=0.2,
    )
    turnover = calculate_turnover(constrained, previous)

    weights = constrained.set_index("asset_id")["target_weight"].to_dict()
    assert weights["AAA"] == pytest.approx(0.4)
    assert weights["BBB"] == pytest.approx(0.1)
    assert turnover.turnover == pytest.approx(0.2)


def test_cost_analysis_compounds_gross_and_net_returns() -> None:
    portfolio_returns = pd.DataFrame(
        {
            "gross_return": [0.10, 0.10],
            "turnover": [0.20, 0.20],
        }
    )
    result = build_cost_analysis(
        portfolio_returns,
        cost_rate=0.01,
    )

    expected_gross = (1.10 * 1.10) - 1.0
    expected_net = (1.098 * 1.098) - 1.0
    assert result.total_gross_return == pytest.approx(expected_gross)
    assert result.total_net_return == pytest.approx(expected_net)
    assert result.total_transaction_cost == pytest.approx(0.004)



def test_annualization_frequency_is_inferred_from_observation_spacing() -> None:
    hourly = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    five_minute = pd.date_range("2024-01-01", periods=4, freq="5min", tz="UTC")

    assert infer_periods_per_year(hourly) == 8766
    assert infer_periods_per_year(five_minute) == 105192


def test_annualization_frequency_uses_median_when_timestamps_have_gaps() -> None:
    timestamps = pd.to_datetime(
        ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z", "2024-01-01T05:00:00Z", "2024-01-01T06:00:00Z"],
        utc=True,
    )

    assert infer_periods_per_year(timestamps) == 8766



def test_static_portfolio_applies_entered_transaction_cost_rate_once_on_initial_deployment() -> None:
    forecasts = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
            "asset_id": ["BTCUSDT"] * 3,
            "actual_return": [0.01, -0.02, 0.015],
            "predicted_volatility": [0.01, 0.01, 0.01],
        }
    )

    result = execute_portfolio(
        forecasts,
        strategy="static",
        volatility_target=0.10,
        max_position=1.0,
        max_turnover=1.0,
        transaction_cost=0.001,
    )

    assert result.metrics["total_turnover"] == pytest.approx(1.0)
    assert result.metrics["total_transaction_cost"] == pytest.approx(0.001)
    assert result.metrics["transaction_cost_rate"] == pytest.approx(0.001)



@pytest.mark.parametrize(
    ("frequency", "expected_periods"),
    [("h", 8766), ("5min", 105192)],
)
def test_risk_targeted_uses_annualized_target_at_observation_frequency(
    frequency: str,
    expected_periods: int,
) -> None:
    timestamps = pd.date_range("2024-01-01", periods=25, freq=frequency, tz="UTC")
    forecasts = pd.DataFrame(
        {
            "timestamp": timestamps,
            "asset_id": ["BTCUSDT"] * len(timestamps),
            "actual_return": [0.001 if index % 2 == 0 else -0.001 for index in range(len(timestamps))],
            "predicted_volatility": [0.01] * len(timestamps),
        }
    )

    result = execute_portfolio(
        forecasts,
        strategy="risk_targeted",
        volatility_target=0.10,
        max_position=1.0,
        max_turnover=1.0,
        transaction_cost=0.0,
        covariance_window=20,
    )

    expected_weight = (0.10 / np.sqrt(expected_periods)) / 0.01
    assert result.observation_count == 5
    assert result.positions["weight"].to_numpy() == pytest.approx(
        np.full(5, expected_weight)
    )
    assert result.returns["predicted_annualized_volatility"].to_numpy() == pytest.approx(
        np.full(5, 0.10)
    )
    assert result.metrics["volatility_target_annualized"] == pytest.approx(0.10)
    assert result.metrics["input_date_count"] == 25
    assert result.metrics["warmup_date_count"] == 20
    assert result.metrics["executed_date_count"] == 5


def test_mean_variance_supports_single_asset_as_fully_invested_baseline() -> None:
    timestamps = pd.date_range("2024-01-01", periods=25, freq="h", tz="UTC")
    forecasts = pd.DataFrame(
        {
            "timestamp": timestamps,
            "asset_id": ["BTCUSDT"] * len(timestamps),
            "actual_return": [0.001 if index % 2 == 0 else -0.001 for index in range(len(timestamps))],
            "predicted_volatility": [0.01] * len(timestamps),
        }
    )

    result = execute_portfolio(
        forecasts,
        strategy="mean_variance",
        volatility_target=0.10,
        max_position=1.0,
        max_turnover=1.0,
        transaction_cost=0.0,
        covariance_window=20,
        risk_aversion=0.06,
    )

    assert result.asset_count == 1
    assert result.observation_count == 5
    assert result.positions["asset_id"].eq("BTCUSDT").all()
    assert result.positions["weight"].to_numpy() == pytest.approx(np.ones(5))


def test_dataset_frequency_controls_annualization_independently_of_sparse_forecast_spacing() -> None:
    timestamps = pd.date_range("2024-01-01", periods=25, freq="61h", tz="UTC")
    forecasts = pd.DataFrame(
        {
            "timestamp": timestamps,
            "asset_id": ["BTCUSDT"] * len(timestamps),
            "actual_return": [0.001 if index % 2 == 0 else -0.001 for index in range(len(timestamps))],
            "predicted_volatility": [0.01] * len(timestamps),
        }
    )
    result = execute_portfolio(
        forecasts, strategy="risk_targeted", volatility_target=0.10,
        max_position=1.0, max_turnover=1.0, transaction_cost=0.0,
        covariance_window=20, periods_per_year=8766,
        observation_interval_seconds=3600.0,
    )
    assert result.metrics["periods_per_year"] == 8766
    assert result.metrics["total_return"] is None
    assert result.metrics["annualized_return"] is None
    assert result.metrics["max_drawdown"] is None
    assert result.metrics["gross_pnl"] is None
    assert result.metrics["net_pnl"] is None
    assert result.metrics["sampled_observation_compound_return"] is not None
    assert result.metrics["sampled_observation_max_drawdown"] is not None
    assert result.metrics["calmar_ratio"] is None
    # Single-bar samples separated by 61 hours cannot be annualized as if
    # each sample were one consecutive hourly return.
    assert result.metrics["annualized_volatility"] is None
    assert result.metrics["sharpe_ratio"] is None
    assert result.metrics["downside_deviation"] is None
    assert result.metrics["sortino_ratio"] is None
    assert result.metrics["annualized_return_valid"] == 0.0
    assert result.metrics["sampling_gap_multiple"] == pytest.approx(61.0)
    assert result.returns["cash_weight"].to_numpy() == pytest.approx(
        1.0 - result.returns["net_exposure"].to_numpy()
    )


def test_risk_targeting_never_leverages_above_one_times_gross_exposure() -> None:
    timestamps = pd.date_range("2024-01-01", periods=25, freq="h", tz="UTC")
    forecasts = pd.DataFrame(
        {
            "timestamp": timestamps.repeat(5),
            "asset_id": ["A", "B", "C", "D", "E"] * len(timestamps),
            "actual_return": [0.0001 if index % 2 == 0 else -0.0001 for index in range(len(timestamps) * 5)],
            "predicted_volatility": [0.0001] * (len(timestamps) * 5),
        }
    )
    result = execute_portfolio(
        forecasts, strategy="risk_targeted", volatility_target=0.50,
        max_position=0.40, max_turnover=1.0, transaction_cost=0.0,
        covariance_window=20, periods_per_year=8766,
        observation_interval_seconds=3600.0,
    )
    weight_sums = result.positions.groupby("timestamp")["weight"].sum()
    assert (weight_sums <= 1.0 + 1e-9).all()
    assert (weight_sums > 0.0).all()
    assert result.positions["weight"].max() <= 0.40 + 1e-9
    np.testing.assert_allclose(
        result.returns["cash_weight"].to_numpy(),
        1.0 - weight_sums.to_numpy(),
        atol=1e-9,
    )
    assert result.metrics["mean_cash_weight"] == pytest.approx(
        result.returns["cash_weight"].mean()
    )


def test_mean_variance_is_long_only_fully_invested_and_respects_position_caps() -> None:
    timestamps = pd.date_range("2024-01-01", periods=40, freq="h", tz="UTC")
    asset_ids = ["A", "B", "C", "D", "E"]
    rows = []
    for t, timestamp in enumerate(timestamps):
        for index, asset in enumerate(asset_ids):
            # Distinct, non-constant return histories keep the covariance matrix estimable.
            value = 0.0002 * np.sin((t + 1) * (index + 1) / 7.0) + (index - 2) * 0.00001
            rows.append({
                "timestamp": timestamp,
                "asset_id": asset,
                "actual_return": value,
                "predicted_volatility": 0.01 + index * 0.0005,
            })
    result = execute_portfolio(
        pd.DataFrame(rows),
        strategy="mean_variance",
        volatility_target=0.10,
        max_position=0.40,
        max_turnover=1.0,
        transaction_cost=0.0,
        covariance_window=30,
        risk_aversion=3.0,
        periods_per_year=8766,
        observation_interval_seconds=3600.0,
    )
    weights = result.positions.pivot(
        index="timestamp", columns="asset_id", values="weight"
    )
    np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 1.0, atol=1e-7)
    assert (weights.to_numpy() >= -1e-10).all()
    assert (weights.to_numpy() <= 0.40 + 1e-9).all()
    assert result.returns["cash_weight"].to_numpy() == pytest.approx(
        np.zeros(result.observation_count), abs=1e-8
    )


@pytest.mark.parametrize(("frequency", "expected"), [("1h", 8766), ("5m", 105192), ("1d", 365), ("1w", 52), ("daily", 365), ("hourly", 8766), ("5min", 105192)])
def test_periods_per_year_uses_registered_dataset_frequency(frequency: str, expected: int) -> None:
    assert periods_per_year_for_frequency(frequency) == expected



def test_portfolio_comparison_suppresses_annualized_metrics_for_sampled_returns() -> None:
    from types import SimpleNamespace

    performance = SimpleNamespace(
        annualized_volatility=0.42,
        sharpe_ratio=1.25,
        sortino_ratio=1.8,
    )

    sampled = _comparison_risk_metrics(performance, contiguous=False)
    assert sampled == {"volatility": None, "sharpe": None, "sortino": None}

    contiguous = _comparison_risk_metrics(performance, contiguous=True)
    assert contiguous == {"volatility": 0.42, "sharpe": 1.25, "sortino": 1.8}



def test_portfolio_comparison_schema_accepts_unavailable_annualized_metrics() -> None:
    item = PortfolioComparisonItem(
        strategy="risk_targeted",
        model="EWMA",
        total_return=None,
        volatility=None,
        sharpe=None,
        sortino=None,
        max_drawdown=None,
        calmar=None,
        var_95=0.02,
        var_99=0.03,
        es_95=0.025,
        turnover=0.1,
        transaction_costs=0.001,
        gross_pnl=None,
        net_pnl=None,
    )
    assert item.volatility is None
    assert item.sharpe is None
    assert item.sortino is None
