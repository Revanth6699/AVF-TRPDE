from __future__ import annotations

import os

from backend.app.workers.experiment_worker import (
    start_background_worker,
    stop_background_worker,
)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.datasets import router as datasets_router
from backend.app.api.v1.experiments import router as experiments_router
from backend.app.api.v1.forecasts import router as forecasts_router
from backend.app.api.v1.risk import router as risk_router
from backend.app.api.v1.risk_research import router as risk_research_router
from backend.app.api.v1.portfolios import router as portfolios_router
from backend.app.api.v1.reports import router as reports_router
from backend.app.api.v1.stress import router as stress_router
from backend.app.api.v1.stress_shocks import router as stress_shocks_router


app = FastAPI(
    title="AVF-TRPDE",
    description=(
        "Adaptive Volatility Forecasting, Tail-Risk & "
        "Portfolio Decision Engine"
    ),
    version="1.0.0",
)


cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "https://avf-trpde.vercel.app,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]


cors_origin_regex = os.getenv(
    "CORS_ORIGIN_REGEX",
    r"^https://avf-trpde-[a-z0-9-]+\.vercel\.app$",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=cors_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(datasets_router)
app.include_router(experiments_router)
app.include_router(forecasts_router)
app.include_router(risk_router)
app.include_router(risk_research_router)
app.include_router(portfolios_router)
app.include_router(reports_router)
app.include_router(stress_router)
app.include_router(stress_shocks_router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Return application health status."""

    return {
        "status": "ok",
        "service": "AVF-TRPDE",
    }


@app.on_event("startup")
def start_durable_experiment_worker() -> None:
    """Start queue processing alongside the Render API when configured."""
    start_background_worker()


@app.on_event("shutdown")
def stop_durable_experiment_worker() -> None:
    """Stop queue polling cleanly when the API process shuts down."""
    stop_background_worker()
