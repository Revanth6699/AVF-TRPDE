from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.datasets import router as datasets_router
from backend.app.api.v1.experiments import router as experiments_router
from backend.app.api.v1.forecasts import router as forecasts_router
from backend.app.api.v1.risk import router as risk_router
from backend.app.api.v1.portfolios import router as portfolios_router
from backend.app.api.v1.reports import router as reports_router
from backend.app.api.v1.stress import router as stress_router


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
app.include_router(portfolios_router)
app.include_router(reports_router)
app.include_router(stress_router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Return application health status."""

    return {
        "status": "ok",
        "service": "AVF-TRPDE",
    }