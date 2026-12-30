# AVF-TRPDE

**Adaptive Volatility Forecasting, Tail-Risk & Portfolio Decision Engine**

AVF-TRPDE is an end-to-end quantitative-finance research platform for evaluating how volatility forecasts can inform market-risk measurement and portfolio decisions. It brings market-data ingestion, statistical and machine-learning models, out-of-sample evaluation, tail-risk analysis, portfolio research, and stress testing into one reproducible workflow.

The central research question is:

> **Can volatility models produce useful out-of-sample risk estimates, and how do those estimates affect portfolio decisions under explicit constraints and transaction costs?**

The project is designed to make that question testable—not to claim that a model can predict markets or guarantee investment performance.

<p align="left">
  <a href="https://avf-trpde.vercel.app/">Live research interface</a> ·
  <a href="https://avf-trpde-backend.onrender.com/docs">REST API documentation</a> ·
  <a href="https://github.com/Revanth6699/AVF-TRPDE">Source code</a>
</p>

> **Research prototype.** AVF-TRPDE does not execute live trades, provide investment advice, or guarantee forecast accuracy, risk protection, or portfolio returns.

## Project at a glance

| Component | Research responsibility |
|---|---|
| Market-data pipeline | Ingests CSV, Parquet, Binance Vision Spot kline data, and configured Twelve Data inputs; validates and maps observations to a canonical OHLCV schema. |
| Volatility research | Compares EWMA, GJR-GARCH, XGBoost, and Regime-XGBoost. |
| Forecast evaluation | Uses chronological out-of-sample evaluation and MAE, RMSE, and QLIKE loss measures. |
| Tail-risk engine | Produces Value at Risk (VaR) and Expected Shortfall (ES) estimates and includes statistical VaR backtesting functionality. |
| Portfolio engine | Evaluates portfolio strategies with exposure constraints, turnover, and transaction-cost assumptions. |
| Stress testing | Applies defined hypothetical shocks to examine portfolio sensitivity. |
| Research reports | Consolidates experiment, forecast, risk, portfolio, and stress-test outputs. |

## Research workflow

1. **Ingest market observations.** Upload canonical CSV or Parquet data, or use the supported Binance Vision Spot kline adapter.
2. **Validate the data.** Check schema, timestamps, OHLCV relationships, duplicates, missing values, and other quality conditions.
3. **Configure an experiment.** Select the dataset, assets, models, and evaluation settings.
4. **Generate volatility forecasts.** Run statistical baselines and feature-based machine-learning models.
5. **Evaluate forecasts out of sample.** Compare forecast errors and loss functions on chronological evaluation observations.
6. **Estimate tail risk.** Calculate VaR and ES and inspect available exception/backtesting diagnostics.
7. **Evaluate portfolio decisions.** Apply strategy rules, position constraints, turnover, and transaction-cost assumptions.
8. **Run stress scenarios and report results.** Inspect scenario sensitivity and consolidate the research outputs.

## Models and quantitative methods

### Volatility forecasting

| Model | Method | Purpose |
|---|---|---|
| EWMA | Exponentially Weighted Moving Average | Statistical baseline that gives more weight to recent observations. |
| GJR-GARCH | Asymmetric GARCH | Models volatility clustering and asymmetric responses to shocks. |
| XGBoost | Gradient-boosted decision trees | Learns nonlinear relationships from engineered market features. |
| Regime-XGBoost | XGBoost with regime information | Incorporates market-regime context into the feature-based forecast. |

### Forecast evaluation

- **MAE:** average absolute forecast error.
- **RMSE:** forecast error measure that penalizes larger errors more heavily.
- **QLIKE:** loss function used to evaluate volatility forecasts.
- **Model Confidence Set (MCS):** statistical comparison procedure used in the documented benchmark.

### Tail risk and portfolio research

- **VaR:** estimated loss threshold at a selected confidence level.
- **Expected Shortfall:** expected loss conditional on exceeding the VaR threshold.
- **Kupiec coverage test:** evaluates unconditional VaR exception frequency.
- **Christoffersen diagnostics:** evaluate exception independence and conditional coverage.
- **Portfolio evaluation:** examines strategy outputs under explicit position, turnover, and transaction-cost assumptions.
- **Stress testing:** evaluates portfolio sensitivity to hypothetical shocks.

The presence of a method in the application does not imply that every run has complete empirical validation. Interpret results using the dataset, evaluation window, configuration, and available diagnostics for that run.

## Demonstrated benchmark

The repository includes a documented multi-asset hourly benchmark using Binance Spot OHLCV observations for BNBUSDT, BTCUSDT, ETHUSDT, SOLUSDT, and XRPUSDT.

| Benchmark detail | Recorded value |
|---|---:|
| Dataset | Binance Spot Multi-Asset Hourly 2023–2026 |
| Assets | 5 cryptocurrency pairs |
| Raw observations | 160,800 rows |
| Forecast evaluation | 2,475 observations per model |
| Tail-risk evaluation | 1,225 observations per model |
| Portfolio records | 16 model-strategy records |
| Stress testing | 5 scenarios per strategy across 4 strategies |

### Forecast result

The chart below is included as visual evidence from the repository's recorded forecast output.

![AVF-TRPDE forecast result](Results/forecast.png)

In the documented benchmark, Regime-XGBoost recorded the lowest aggregate MAE (0.002950) and RMSE (0.005318) among the four compared models. GJR-GARCH recorded the most negative numerical QLIKE value (-9.2499). The QLIKE ranking therefore differs from the MAE/RMSE ranking.

The Model Confidence Set retained EWMA and GJR-GARCH for all five assets. The QLIKE difference between XGBoost and Regime-XGBoost was not statistically significant at the 5% level for any of the five assets. These results describe this benchmark only; they do not establish that one model will perform best in other periods or markets.

See [Results/results.md](Results/results.md) for the complete reported metrics, evaluation details, and limitations.

### Benchmark interpretation and limitations

The saved report identifies a median timestamp gap of approximately 61 hours in the dataset described as hourly. This means the source should not be interpreted as a complete uninterrupted hourly sequence for every asset. The saved portfolio set also contains a duplicate model-strategy record and a missing combination, and it does not provide usable net-return or maximum-drawdown values. The report therefore makes no portfolio outperformance claim and does not present a complete VaR backtesting conclusion.

These caveats matter: the project distinguishes implemented functionality, automated software checks, and empirical evidence rather than treating them as interchangeable.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, React Router, Recharts |
| Backend and API | Python, FastAPI, Pydantic |
| Quantitative research | NumPy, Pandas, SciPy, Statsmodels, arch |
| Machine learning | scikit-learn, XGBoost, hmmlearn |
| Data and storage | DuckDB, PyArrow, CSV, Parquet, Supabase |
| Testing | Pytest, HTTPX, frontend linting and production-build checks |
| Automation | GitHub Actions |

## Architecture

The application separates the user interface, API layer, data pipeline, research methods, and persistence concerns.

- The **React/TypeScript frontend** provides the research workspace for datasets, experiments, forecasts, risk, portfolios, stress testing, and reports.
- The **FastAPI backend** exposes versioned API routes and coordinates data, experiment, forecast, risk, and portfolio operations.
- The **data layer** handles supported source formats, canonical observations, validation, and dataset quality.
- The **research layer** contains feature engineering, volatility models, forecast evaluation, and statistical comparisons.
- The **portfolio and risk layers** apply risk estimates, strategy rules, constraints, and cost assumptions.
- **Supabase and DuckDB-related components** support application data and research storage workflows.

## Run locally

### Prerequisites

- Python 3.11 or newer
- Node.js and npm compatible with the Vite project
- Git

### 1. Clone the repository

    git clone https://github.com/Revanth6699/AVF-TRPDE.git
    cd AVF-TRPDE

### 2. Set up the backend

Create and activate a virtual environment.

**Windows PowerShell**

    python -m venv .venv
    .venv\Scripts\Activate.ps1

**macOS/Linux**

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

Create the local environment file:

**Windows PowerShell**

    Copy-Item .env.example .env

**macOS/Linux**

    cp .env.example .env

Add credentials only for integrations you intend to use. For example, Supabase settings belong on the backend:

    SUPABASE_URL=
    SUPABASE_SERVICE_ROLE_KEY=

A Twelve Data API key is required only when using that provider. Do not commit secrets or expose server-side credentials through frontend environment variables.

Start the API from the repository root:

    uvicorn backend.app.main:app --reload

The backend is available at http://localhost:8000 and its interactive API documentation at http://localhost:8000/docs.

### 3. Set up the frontend

Open a second terminal:

    cd frontend1
    npm ci

Create the frontend environment file from the example:

**Windows PowerShell**

    Copy-Item .env.example .env.local

**macOS/Linux**

    cp .env.example .env.local

Set the backend URL in frontend1/.env.local:

    VITE_API_BASE_URL=http://localhost:8000

Start the frontend:

    npm run dev

Open the local URL printed by Vite, normally http://localhost:5173.

### 4. Run checks

From the repository root, with the Python environment active:

    pytest

From the frontend1 directory:

    npm run lint
    npm run build

## Data contract

Canonical CSV and Parquet uploads use the following fields:

    timestamp,asset_id,open,high,low,close,volume
    2025-01-02T09:15:00Z,BTCUSDT,93500,93600,93400,93550,12.5

The asset/timestamp pair must be unique. Timestamps must be parseable, OHLCV fields numeric, prices positive, high/low relationships valid, and volume non-negative. Raw Binance Vision Spot kline files use the dedicated source format and symbol input; they should not be manually reshaped before upload.

See [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) for the ingestion contract and [docs/MULTI_ASSET_UNIVERSE.md](docs/MULTI_ASSET_UNIVERSE.md) for the documented multi-asset data workflow.

## Project boundaries

AVF-TRPDE is a research and engineering project. It is not a broker, trading system, or investment product. Historical results do not predict future performance. Synthetic fixtures support software testing and must not be presented as empirical market evidence. The current free hosting configuration does not guarantee that backend-local files persist across restarts or redeployments.

The project prioritizes reliable data handling, chronological evaluation, transparent metrics, and reproducible research over adding commercial product features.

## Author

**Revanth Kumar** · [GitHub](https://github.com/Revanth6699)

## Disclaimer

For educational and research purposes only. Nothing in this repository or its outputs is financial advice or a recommendation to buy or sell any financial instrument.
