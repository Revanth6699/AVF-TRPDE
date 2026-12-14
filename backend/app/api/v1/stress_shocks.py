from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.storage import storage


router = APIRouter(prefix="/stress", tags=["Stress Testing"])


class PortfolioShock(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    immediate_shock: float = Field(gt=-1.0, le=2.0)
    subsequent_period_return: float = Field(gt=-1.0, le=2.0)
    horizon_periods: int = Field(ge=0, le=1000)


class StressShockRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_name: str = Field(min_length=1)
    strategy: str = Field(min_length=1)
    scenarios: Annotated[list[PortfolioShock], Field(min_length=1, max_length=30)]

    @field_validator("scenarios")
    @classmethod
    def unique_names(cls, value: list[PortfolioShock]) -> list[PortfolioShock]:
        names = [item.name.strip().casefold() for item in value]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("Scenario names must be non-empty and unique.")
        return value


@router.post("/shocks")
def run_portfolio_shocks(request: StressShockRequest) -> dict:
    """Apply explicit parallel portfolio-level shocks to the saved portfolio NAV."""
    portfolio = storage.get_portfolio(request.experiment_name, request.strategy)
    if portfolio is None or portfolio.get("status") != "completed":
        # Current executions are persisted as immutable portfolio_runs. The
        # legacy portfolio_results table is retained for backward compatibility.
        matching_runs = [
            item for item in storage.list_portfolio_runs(request.experiment_name)
            if item.get("strategy") == request.strategy and item.get("status") == "completed"
        ]
        portfolio = matching_runs[0] if matching_runs else None
    if portfolio is None:
        raise HTTPException(status_code=404, detail="Completed portfolio execution was not found.")
    series = portfolio.get("return_series") or []
    if not series:
        raise HTTPException(status_code=409, detail="The saved portfolio has no return series.")

    returns = np.asarray([row.get("net_return") for row in series], dtype=float)
    if returns.ndim != 1 or len(returns) < 2 or not np.isfinite(returns).all() or (returns <= -1.0).any():
        raise HTTPException(status_code=409, detail="Saved portfolio returns are invalid for stress analysis.")

    baseline_nav = float(np.prod(1.0 + returns))
    if not np.isfinite(baseline_nav) or baseline_nav <= 0:
        raise HTTPException(status_code=409, detail="Baseline portfolio NAV is not positive and finite.")

    results = []
    for scenario in request.scenarios:
        scenario_nav = baseline_nav * (1.0 + scenario.immediate_shock) * (
            1.0 + scenario.subsequent_period_return
        ) ** scenario.horizon_periods
        if not np.isfinite(scenario_nav) or scenario_nav < 0:
            raise HTTPException(status_code=422, detail=f"Scenario '{scenario.name}' produced an invalid NAV.")
        results.append(
            {
                "scenario": scenario.name,
                "immediate_shock": scenario.immediate_shock,
                "subsequent_period_return": scenario.subsequent_period_return,
                "horizon_periods": scenario.horizon_periods,
                "baseline_nav_from_initial_capital": baseline_nav,
                "stressed_nav_from_initial_capital": float(scenario_nav),
                "incremental_loss_vs_baseline": float(baseline_nav - scenario_nav),
                "incremental_loss_pct_vs_baseline": float(1.0 - scenario_nav / baseline_nav),
                "stress_loss_pct_vs_initial_capital": float(1.0 - scenario_nav),
            }
        )

    payload = {
        "experiment_name": request.experiment_name,
        "strategy": request.strategy,
        "baseline_observations": int(len(returns)),
        "baseline_nav_from_initial_capital": baseline_nav,
        "results": results,
        "method": (
            "Deterministic parallel portfolio-level shock applied to the saved net NAV, "
            "followed by a constant user-specified periodic return for the requested horizon. "
            "Scenarios are hypothetical and have no assigned probability."
        ),
        "limitations": [
            "This is a portfolio-level parallel shock, not an asset-specific repricing model.",
            "It does not infer shock probabilities or simulate correlations, liquidity, margin calls, or rebalancing.",
            "Results are conditional on the saved portfolio NAV and the explicitly supplied scenario assumptions.",
        ],
    }
    storage.upsert_report(
        {
            "experiment_name": request.experiment_name,
            "dataset_name": portfolio["dataset_name"],
            "report_type": f"stress_shocks__{request.strategy}",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sections": payload,
            "status": "completed",
        }
    )
    return payload


@router.get("/shocks/{experiment_name}/{strategy}")
def get_portfolio_shocks(experiment_name: str, strategy: str) -> dict:
    """Retrieve the most recently saved deterministic shock analysis."""
    report = storage.get_report(experiment_name, f"stress_shocks__{strategy}")
    if report is None:
        raise HTTPException(status_code=404, detail="No saved portfolio shock analysis was found.")
    return report.get("sections", {})
