# AVF-TRPDE

**Adaptive Volatility Forecasting, Tail-Risk and Portfolio Decision Engine**

AVF-TRPDE is an educational quantitative-finance and machine-learning research project. It studies whether volatility forecasts and market-regime information can improve tail-risk estimates and portfolio decisions. It is a research prototype, not a trading service or investment product.

## Research questions

- How do EWMA, GJR-GARCH and XGBoost compare on out-of-sample volatility forecasts?
- Does regime information add measurable value beyond non-regime baselines?
- How well do VaR and Expected Shortfall forecasts describe realized losses?
- Do forecast-driven portfolio exposures improve risk-adjusted outcomes after turnover and transaction costs?
- Are results stable across assets and evaluation periods?

No model is assumed to be best. Conclusions must come from reproducible experiments on documented market data.

## Research workflow

1. **Market data** — upload OHLCV data or configure a supported provider; validate the observations and record dataset metadata.
2. **Volatility research** — construct time-aware features and run EWMA, GJR-GARCH, XGBoost and regime-aware experiments.
3. **Forecast evaluation** — use chronological walk-forward evaluation and report MAE, RMSE and variance-based QLIKE. Use paired comparisons and uncertainty estimates where sample sizes permit.
4. **Tail risk** — estimate VaR and Expected Shortfall and evaluate VaR exceptions with Kupiec and Christoffersen diagnostics.
5. **Portfolio decisions** — compare static, buy-and-hold and forecast-driven risk-targeted portfolios under position, turnover and transaction-cost constraints.
6. **Research evidence** — inspect forecasts, risk diagnostics, portfolio performance and generated reports. Stress analysis is supplementary, not a substitute for out-of-sample validation.

See docs/PROJECT_SCOPE.md and docs/DATA_CONTRACT.md for the boundaries and input requirements.

## Current implementation

The repository contains a FastAPI backend, research modules for volatility forecasting and evaluation, risk and portfolio engines, automated tests, and a React/TypeScript research workspace.

Implemented code is not the same as validated research. Synthetic tests establish software behavior only. They do not establish predictive value, risk calibration or profitable portfolio decisions. The complete real-market workflow still requires end-to-end verification using documented datasets and reproducible settings. Do not present synthetic fixture results as empirical findings.

The portfolio API requires both a **forecast model** (for example, EWMA or XGBoost) and a **portfolio strategy** (static, buy-and-hold or risk-targeted). They are separate choices: the forecast model supplies risk estimates; the portfolio strategy determines how exposures are formed.

## Data input

The canonical OHLCV format currently expected by CSV/Parquet ingestion is:

    timestamp,asset_id,open,high,low,close,volume
    2025-01-02T09:15:00Z,BTCUSDT,93500,93600,93400,93550,12.5

- timestamp must be parseable; use UTC timestamps consistently.
- asset_id identifies the instrument.
- OHLCV values must be numeric and pass price-range validation.
- Each asset_id/timestamp pair must be unique.
- Intraday observations are recommended for realized-volatility research. Daily data alone is insufficient for the current intraday realized-volatility target construction; a matching intraday dataset is required.

**Important:** the upload endpoint currently expects this normalized schema. Raw Binance Vision spot kline CSV files are supported through the explicit Binance Vision input format and symbol fields. The adapter retains the original bytes and writes a separate canonical OHLCV artifact; the raw SHA-256 and parsing metadata are stored in a sidecar. This currently covers the documented 12-column spot-kline layout, not every Binance market/export format. See docs/DATA_CONTRACT.md.

Dataset metadata registration is not the same as uploading market observations. A registered record without a corresponding data file or supported provider configuration cannot be used to run an experiment. The current backend stores uploaded files on its local filesystem; the deployed free Render instance does not provide durable persistence across restarts/redeployments.

## Technology

- **Backend:** Python 3.11+, FastAPI, Pydantic
- **Research/data:** NumPy, Pandas, SciPy, Statsmodels, arch, scikit-learn, XGBoost, hmmlearn
- **Storage/formats:** DuckDB, PyArrow, CSV and Parquet
- **Frontend:** React, TypeScript, Vite, Recharts
- **Tests:** Pytest, HTTPX; frontend lint and production build checks

## Run locally

### Backend

    git clone https://github.com/Revanth6699/AVF-TRPDE.git
    cd AVF-TRPDE
    python -m venv .venv

Activate the environment:

Windows PowerShell:

    .venv\Scripts\Activate.ps1

macOS/Linux:

    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

Copy .env.example to .env. Configure provider credentials only if using the relevant external data source. Never commit secrets.

Start the API from the repository root:

    uvicorn backend.app.main:app --reload

API documentation is available at http://localhost:8000/docs.

Run backend tests:

    pytest

### Frontend

    cd frontend1
    npm ci

Copy .env.example to .env.local and set:

    VITE_API_BASE_URL=http://localhost:8000

Run the development server and checks:

    npm run dev
    npm run lint
    npm run build

## Validation standard

Before treating a result as research evidence, record:

- original data source, retrieval date, symbol, frequency and date range;
- immutable raw-file checksum and any adapter/version used;
- missing, duplicate, invalid and outlier observations;
- target definition, forecast horizon and feature availability at each forecast origin;
- chronological train/test boundaries and all model parameters;
- per-asset out-of-sample metrics and relevant statistical uncertainty;
- VaR/ES exception counts and backtest limitations;
- portfolio constraints, turnover and transaction-cost assumptions.

Random train/test splits are not appropriate for the primary time-series evaluation. No future observations may influence features, model fitting, regime estimation, risk estimates or portfolio sizing at an earlier forecast origin.

## Limitations

- This is not a broker integration and does not place live orders.
- Historical backtests do not guarantee future performance.
- VaR and ES estimates are sensitive to data, model assumptions and tail sample size.
- A passing automated test suite is not proof of real-market validity.
- Deployed local-file and DuckDB persistence is not durable on the current free hosting setup.
- No accuracy, risk reduction or investment return is claimed without verified empirical evidence.

## Author

**Revanth Kumar** · https://github.com/Revanth6699

## Disclaimer

For educational and research purposes only. Not financial advice or a recommendation to buy or sell any financial instrument.
