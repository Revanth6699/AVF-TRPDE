# AVF-TRPDE

**Adaptive Volatility Forecasting, Tail-Risk & Portfolio Decision Engine**

AVF-TRPDE is a quantitative-finance research application for studying market volatility, forecasting risk, evaluating portfolio strategies, and generating reproducible research reports. It combines a Python/FastAPI research backend with a React/TypeScript dashboard.

> **Research prototype only.** This project does not execute live trades, provide investment advice, or guarantee forecast accuracy or portfolio returns.

**Live application:** https://avf-trpde.vercel.app/  
**API documentation:** https://avf-trpde-backend.onrender.com/docs  
**Repository:** https://github.com/Revanth6699/AVF-TRPDE

## Screenshot

![AVF-TRPDE overview dashboard](Results/Overview.png)

See the [research results and model evaluation](Results/results.md) for benchmark metrics, model comparisons, tail-risk estimates, portfolio coverage and stress-testing notes.

## What does it do?

The platform provides an end-to-end workflow for quantitative volatility and portfolio research:

| Area | What it does |
|---|---|
| **Overview** | Summarizes the research workspace and recent activity. |
| **Datasets** | Registers and ingests market OHLCV data, with validation and data-quality checks. |
| **Experiments** | Runs volatility research using EWMA, GJR-GARCH, XGBoost and Regime-XGBoost. |
| **Forecasts** | Compares out-of-sample volatility forecasts using MAE, RMSE and QLIKE. |
| **Risk engine** | Estimates Value at Risk (VaR) and Expected Shortfall (ES), and evaluates VaR exceptions with statistical backtests. |
| **Portfolios** | Evaluates portfolio strategies with exposure constraints, turnover and transaction-cost assumptions. |
| **Stress testing** | Applies hypothetical market shocks to examine portfolio sensitivity. |
| **Reports** | Brings experiment, forecast, risk and portfolio results together in research reports. |

### Research workflow

1. Prepare and upload market data.
2. Validate the dataset and inspect its quality report.
3. Configure and run a chronological volatility experiment.
4. Compare model forecasts on out-of-sample observations.
5. Evaluate tail-risk estimates and VaR backtests.
6. Run portfolio analysis with explicit strategy and cost assumptions.
7. Inspect stress scenarios and generate a research report.

### Models and evaluation

- **Volatility models:** EWMA, GJR-GARCH, XGBoost and Regime-XGBoost.
- **Forecast metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and Quasi-Likelihood (QLIKE).
- **Tail-risk measures:** VaR at configurable confidence levels and Expected Shortfall.
- **Backtesting:** Kupiec coverage and Christoffersen independence/conditional-coverage diagnostics where supported by the evaluation run.
- **Portfolio analysis:** Strategy comparisons with position, turnover and transaction-cost constraints.

Model names indicate implemented research methods; they do not imply that one model is consistently superior. Results depend on the selected dataset, evaluation window and configuration.

## Evaluated market data and research coverage

The main documented empirical benchmark uses **Binance Spot hourly OHLCV market data** across five cryptocurrency pairs:

| Dataset | Instruments | Frequency | Observation records | UTC date range |
|---|---:|---:|---:|---|
| Binance Spot Multi-Asset Hourly 2023-2026 | BNBUSDT, BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT (5 assets) | 1 hour | **160,800 rows** | 2023-04-01 00:00 to 2026-11-30 23:00 |

The source observations contain timestamped open, high, low, close and volume values for each asset. The benchmark's registered full research report records the following evaluation coverage:

| Research component | Recorded coverage |
|---|---:|
| Out-of-sample volatility forecasts | **2,475 observations per model**, across 5 assets |
| Tail-risk evaluation | **1,225 observations per model** |
| Portfolio analysis | **16 model-strategy records** |
| Stress testing | **5 valid scenarios for each of 4 strategies** |

These counts describe different stages of the workflow and must not be added together as if they were unique market-data rows. The 160,800 figure is the raw dataset row count; forecast and risk counts are evaluation observations, while portfolio and stress counts refer to saved analysis records/scenarios.

**Coverage caveats:** the saved hourly experiment was found to have a median timestamp gap of approximately 61 hours, so the hourly label does not mean every asset has a complete, uninterrupted hourly series. The 16 portfolio records also contain an uneven model-strategy combination set (one duplicate and one missing combination). Portfolio return and maximum-drawdown values were not available in that full-run report. These limitations should be considered when interpreting the results; the counts are coverage documentation, not evidence that the models are accurate or profitable.

## Technology stack

- **Frontend:** React, TypeScript, Vite, React Router, Recharts
- **Backend:** Python 3.11+, FastAPI, Pydantic
- **Research and ML:** NumPy, Pandas, SciPy, Statsmodels, arch, scikit-learn, XGBoost, hmmlearn
- **Data and storage:** DuckDB, PyArrow, CSV, Parquet, Supabase
- **Testing:** Pytest, HTTPX, frontend lint and production-build checks

## How to run it

### Prerequisites

- Python 3.11 or newer
- Node.js compatible with the Vite version in `frontend1/package.json`
- npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Revanth6699/AVF-TRPDE.git
cd AVF-TRPDE
```

### 2. Configure and start the backend

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install Python dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a local environment file from the example:

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Set only the credentials required by the integrations you intend to use. Supabase configuration, when used, belongs on the backend:

```dotenv
SUPABASE_URL=
SUPABASE_SERVICE_ROLE_KEY=
```

A Twelve Data API key is needed only when using that provider. Never put server-side credentials in frontend variables, commit them to Git, or share them publicly.

Start the API from the repository root:

```bash
uvicorn backend.app.main:app --reload
```

Backend API: http://localhost:8000  
Interactive API docs: http://localhost:8000/docs

### 3. Configure and start the frontend

Open a second terminal:

```bash
cd frontend1
npm ci
```

Create the frontend environment file.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env.local
```

**macOS / Linux**

```bash
cp .env.example .env.local
```

Set the backend URL in `frontend1/.env.local`:

```dotenv
VITE_API_BASE_URL=http://localhost:8000
```

Start the Vite development server:

```bash
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

### 4. Run checks

From the repository root, with the Python virtual environment active:

```bash
pytest
```

From `frontend1`:

```bash
npm run lint
npm run build
```

## Data format

For canonical CSV or Parquet uploads, use these columns:

```csv
timestamp,asset_id,open,high,low,close,volume
2025-01-02T09:15:00Z,BTCUSDT,93500,93600,93400,93550,12.5
```

- Timestamps must be parseable and consistently represented.
- `asset_id` identifies the instrument.
- OHLCV fields must be numeric and pass price/volume validation.
- Each `asset_id` + `timestamp` pair must be unique.
- Raw Binance Vision spot-kline CSVs are supported through the dedicated Binance Vision input format; provide the symbol and do not manually reshape the source file.

Read [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) for ingestion details and [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) for project boundaries.

## Important limitations

- This is a research and educational system, not a broker or live-trading platform.
- Historical backtests do not predict or guarantee future performance.
- Time-series evaluation must respect chronological train/test boundaries to avoid look-ahead leakage.
- Synthetic test fixtures verify software behavior; they are not empirical market evidence.
- The current deployed free hosting setup does not guarantee durable persistence for backend local files across service restarts or redeployments.
- Results should not be described as validated unless the underlying dataset, evaluation setup and outputs have been checked.

## Author

**Revanth Kumar** · [GitHub](https://github.com/Revanth6699)

## Disclaimer

For educational and research purposes only. Nothing in this repository or its outputs is financial advice or a recommendation to buy or sell any financial instrument.
