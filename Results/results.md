# AVF-TRPDE | Benchmark Results

**Experiment:** `multi-asset-hourly-benchmark-2023-2026`  
**Report:** `full_research_report`  
**Generated:** 14 December 2026  
**Status:** 7 of 7 report sections completed

> This document presents the recorded results from one completed multi-asset hourly benchmark. It does not combine results from the separate BTC/USD Bitstamp or BTCUSDT 5-minute experiments.

---

## Executive summary

The benchmark compares four volatility models on five Binance Spot cryptocurrency pairs. Regime-XGBoost recorded the lowest aggregate MAE and RMSE, narrowly ahead of XGBoost. However, the Model Confidence Set retained EWMA and GJR-GARCH for all five assets, and the QLIKE difference between the two machine-learning models was not statistically significant at the 5% level for any asset.

The report also contains tail-risk estimates, portfolio records and hypothetical stress scenarios. It does **not** contain the complete VaR backtest statistics or usable portfolio return and drawdown values needed to make claims about risk calibration or portfolio outperformance.

| Benchmark coverage | Recorded value |
|---|---:|
| Raw OHLCV observations | **160,800 rows** |
| Cryptocurrency pairs | **5** |
| Forecast evaluation | **2,475 observations per model** |
| Tail-risk evaluation | **1,225 observations per model** |
| Portfolio model-strategy records | **16** |
| Stress scenarios | **5 per strategy across 4 strategies** |

---

## 1. Dataset and evaluation setup

### Market data

| Attribute | Details |
|---|---|
| Dataset | Binance Spot Multi-Asset Hourly 2023-2026 |
| Instruments | BNBUSDT · BTCUSDT · ETHUSDT · SOLUSDT · XRPUSDT |
| Number of assets | 5 |
| Sampling interval | 1 hour |
| Raw dataset size | 160,800 OHLCV rows |
| Evaluation window | 1 April 2023 – 30 November 2026 (UTC) |
| Input fields | Timestamp, open, high, low, close, volume |

The raw row count represents the source market observations. Forecast and risk counts below represent model-evaluation samples; they are not additional raw dataset rows.

### Evaluation approach

The experiment uses chronological, out-of-sample evaluation. Models are compared on the same reported benchmark, using forecast-loss metrics and separate tail-risk measures. The values are aggregate results from this run and should not be assumed to generalize to other periods or asset universes.

---

## 2. Volatility models

| Model | Method | Role in the comparison |
|---|---|---|
| **EWMA** | Exponentially Weighted Moving Average | Adaptive volatility baseline with greater weight on recent observations |
| **GJR-GARCH** | Asymmetric Generalized Autoregressive Conditional Heteroskedasticity | Models volatility clustering and asymmetric shock effects |
| **XGBoost** | Gradient-boosted decision trees | Learns nonlinear relationships from engineered market features |
| **Regime-XGBoost** | XGBoost with market-regime information | Adds regime context to the feature-based volatility forecast |

---

## 3. Out-of-sample forecast performance

**Evaluation sample:** 2,475 observations per model.

| Model | MAE ↓ | RMSE ↓ | QLIKE |
|---|---:|---:|---:|
| EWMA | 0.003926 | 0.005563 | -9.1279 |
| GJR-GARCH | 0.004081 | 0.005659 | **-9.2499** |
| XGBoost | 0.002956 | 0.005327 | -5.5245 |
| **Regime-XGBoost** | **0.002950** | **0.005318** | -5.4569 |

**Reading the metrics**

- **MAE:** average absolute difference between forecast and realized volatility. Lower is better.
- **RMSE:** gives greater weight to larger forecast errors. Lower is better.
- **QLIKE:** volatility forecast loss function. Interpret comparisons on the same target, scale and implementation; do not compare its raw value directly with MAE or RMSE.

Regime-XGBoost recorded the lowest aggregate MAE and RMSE. GJR-GARCH recorded the most negative numerical QLIKE value in this table. The metrics therefore do not identify one model as the winner across every evaluation criterion.

### Forecast-error reduction

The following percentages are calculated from the rounded MAE and RMSE values above. They describe relative error differences in this benchmark only.

| Model comparison | MAE reduction | RMSE reduction |
|---|---:|---:|
| Regime-XGBoost vs EWMA | 24.86% | 4.40% |
| Regime-XGBoost vs GJR-GARCH | 27.71% | 6.03% |
| XGBoost vs EWMA | 24.71% | 4.24% |
| XGBoost vs GJR-GARCH | 27.57% | 5.87% |

These reductions are descriptive, not evidence of statistically significant improvement for every asset or future period.

### Model Confidence Set findings

- EWMA and GJR-GARCH were retained in the Model Confidence Set for **all five assets**.
- The QLIKE difference between XGBoost and Regime-XGBoost was **not statistically significant at the 5% level for any of the five assets**.
- Other machine-learning versus baseline comparisons showed statistically significant differences in several cases. The report summary does not include the full test-statistic and p-value table, so those values are not reproduced here.

The aggregate error ranking and Model Confidence Set answer different questions: one compares average loss, while the other identifies models that cannot be statistically eliminated under the test procedure.

---

## 4. Tail-risk estimates

**Evaluation sample:** 1,225 observations per model.  
**Units:** decimal-return units. Values below are reported mean estimates.

| Model | Mean VaR 95% | Mean VaR 99% | Mean ES 95% |
|---|---:|---:|---:|
| EWMA | 0.01043 | 0.02022 | 0.01672 |
| GJR-GARCH | 0.00942 | 0.01850 | 0.01476 |
| XGBoost | 0.01039 | 0.02150 | 0.01802 |
| Regime-XGBoost | 0.01044 | 0.02079 | 0.01709 |

- **VaR 95% / 99%:** estimated loss thresholds at the corresponding confidence levels.
- **ES 95%:** expected loss severity conditional on losses exceeding the 95% VaR threshold.

These are average model estimates. They are not realized loss rates, exception frequencies or proof that the risk forecasts are calibrated. A lower VaR or ES estimate is not automatically better; calibration against realized outcomes matters.

### Backtesting status

The 14 December report snapshot does not contain the per-model VaR exception counts, observed breach rates, Kupiec p-values or Christoffersen independence and conditional-coverage p-values.

Backtesting functionality was added to the application after this report snapshot, but regenerated database-backed results are not included here. **No VaR backtesting conclusion is claimed in this document.**

---

## 5. Portfolio evaluation

The report recorded **16 portfolio model-strategy records**.

The saved set is not a complete one-to-one model/strategy grid: EWMA with the risk-targeted strategy appears twice, while EWMA with buy-and-hold is missing.

The full-run report does not provide usable net-return or maximum-drawdown values for this portfolio set. For that reason:

- No strategy performance ranking is presented.
- No portfolio outperformance claim is made.
- The count of 16 refers to saved records, not 16 distinct successful model-strategy combinations.

---

## 6. Stress testing

The report recorded **five valid hypothetical stress scenarios for each of four strategies**.

The saved results are associated with strategies and are not attributed to individual volatility models in the report output. Stress scenarios are deterministic sensitivity exercises; they are not forecasts of future market events.

The report snapshot does not provide a complete model-attributed impact table. Therefore, it does not support a claim that one model or strategy is the most resilient.

---

## 7. Data quality and limitations

The hourly dataset has a reported **median timestamp gap of approximately 61 hours**. The hourly source interval should not be interpreted as a complete, uninterrupted hourly sequence for every asset.

This gap is material when interpreting chronological validation: adjacent observations may be separated by substantially more than one hour. It should be considered when assessing the effective time represented by the evaluation samples.

Other limitations of this report snapshot:

1. Complete VaR backtesting statistics are not included.
2. Usable portfolio net-return and maximum-drawdown figures are not available.
3. The saved portfolio model-strategy set contains a duplicate and a missing combination.
4. Stress-test results are not attributed to individual volatility models.

These limitations are stated to keep the interpretation aligned with the evidence available in the report.

---

## 8. Metric reference

| Metric | Purpose | Interpretation |
|---|---|---|
| MAE | Average absolute forecast error | Lower is better |
| RMSE | Forecast error with greater penalty for large deviations | Lower is better |
| QLIKE | Loss function for volatility forecasts | Compare on the same target and scale |
| VaR 95% / 99% | Tail-loss threshold at a confidence level | Assess calibration against realized exceptions |
| ES 95% | Average loss beyond the VaR 95% threshold | Assess tail severity and calibration |
| MCS | Statistical model-comparison procedure | Membership is not a performance ranking |
| Kupiec test | Unconditional VaR coverage | Tests whether exception frequency matches the expected rate |
| Christoffersen test | Exception independence / conditional coverage | Tests clustering and conditional coverage behaviour |

---

## Research-use statement

The results in this file describe a historical research run for the stated dataset and evaluation window. They are not live-trading results, investment advice, or a guarantee of future forecast accuracy or portfolio performance.

For the application workflow, data ingestion details and setup instructions, see the [project README](../README.md).
