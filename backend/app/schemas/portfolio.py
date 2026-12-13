from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PortfolioRequest(BaseModel):
    """Request schema for a portfolio experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = Field(min_length=1)
    dataset_name: str = Field(min_length=1)
    strategy: str = Field(min_length=1)
    model: str = Field(min_length=1)
    assets: list[str] = Field(min_length=1)

    start_timestamp: datetime
    end_timestamp: datetime

    volatility_target: float = Field(gt=0.0)
    max_position: float = Field(gt=0.0)
    max_turnover: float = Field(gt=0.0)
    transaction_cost: float = Field(ge=0.0)
    covariance_window: int = Field(default=60, ge=20, le=1000)
    risk_aversion: float = Field(default=0.06, ge=0.01, le=0.11, multiple_of=0.01)

    @field_validator("risk_aversion")
    @classmethod
    def validate_risk_aversion_step(cls, value: float) -> float:
        if abs(value * 100 - round(value * 100)) > 1e-8:
            raise ValueError("risk_aversion must use increments of 0.01.")
        return value


class PortfolioPosition(BaseModel):
    """Portfolio position for one asset at one timestamp."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    asset_id: str = Field(min_length=1)
    weight: float


class PortfolioResponse(BaseModel):
    """Portfolio experiment response."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    dataset_name: str
    strategy: str
    model: str | None = None

    positions: list[PortfolioPosition]
    return_series: list[dict] = Field(default_factory=list)
    performance: dict[str, float | None] = Field(default_factory=dict)

    observation_count: int = Field(ge=0)
    asset_count: int = Field(ge=0)

    status: str
    run_id: str | None = None
    created_at: datetime | None = None
    configuration: dict = Field(default_factory=dict)


class PortfolioMetric(BaseModel):
    """Single portfolio performance metric."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(min_length=1)
    value: float | None


class PortfolioEvaluationResponse(BaseModel):
    """Portfolio performance evaluation."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    strategy: str

    metrics: list[PortfolioMetric]

    observation_count: int = Field(ge=0)
    asset_count: int = Field(ge=0)


class PortfolioComparisonItem(BaseModel):
    """Portfolio comparison result for one strategy."""

    model_config = ConfigDict(extra="forbid")

    strategy: str = Field(min_length=1)
    model: str = Field(min_length=1)

    total_return: float | None
    volatility: float | None = Field(default=None, ge=0.0)
    sharpe: float | None
    sortino: float | None
    max_drawdown: float | None
    calmar: float | None

    var_95: float
    var_99: float
    es_95: float

    turnover: float = Field(ge=0.0)
    transaction_costs: float = Field(ge=0.0)
    gross_pnl: float | None
    net_pnl: float | None


class PortfolioComparisonResponse(BaseModel):
    """Comparison of portfolio strategies."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str

    strategies: list[PortfolioComparisonItem]

    observation_count: int = Field(ge=0)
    asset_count: int = Field(ge=0)


class PortfolioRunResult(BaseModel):
    """Result of a single portfolio strategy execution."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    status: str
    result: dict


class PortfolioRunResponse(BaseModel):
    """Response for a batch portfolio execution."""

    model_config = ConfigDict(extra="forbid")

    experiment_count: int = Field(ge=0)
    successful_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    all_successful: bool

    results: list[PortfolioRunResult]
