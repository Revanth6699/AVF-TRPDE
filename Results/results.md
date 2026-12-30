# Empirical Benchmark Report

**Project:** AVF-TRPDE — Adaptive Volatility Forecasting, Tail-Risk & Portfolio Decision Engine  
**Experiment:** multi-asset-hourly-benchmark-2023-2026  
**Report:** full_research_report  
**Generated:** 14 December 2026  
**Report status:** 7 of 7 sections completed

> This report documents one completed multi-asset benchmark. It does not combine results from the separate BTC/USD Bitstamp or BTCUSDT five-minute experiments.

## Executive summary

This benchmark compares four volatility forecasting approaches across five Binance Spot cryptocurrency pairs. Regime-XGBoost recorded the lowest aggregate MAE and RMSE, narrowly ahead of XGBoost. GJR-GARCH recorded the most negative numerical QLIKE value. The Model Confidence Set retained EWMA and GJR-GARCH for all five assets, while the QLIKE difference between XGBoost and Regime-XGBoost was not statistically significant at the 5% level for any asset.

The report also records tail-risk estimates, portfolio model-strategy records, and hypothetical stress scenarios. It does not include complete VaR backtesting statistics or usable portfolio net-return and maximum-drawdown values. Consequently, this report does not claim calibrated VaR performance or portfolio outperformance.

| Benchmark coverage | Recorded value |
|---|---:|
| Raw OHLCV observations | 160,800 rows |
| Cryptocurrency pairs | 5 |
| Forecast evaluation | 2,475 observations per model |
| Tail-risk evaluation | 1,225 observations per model |
| Portfolio model-strategy records | 16 |
| Stress scenarios | 5 per strategy across 4 strategies |

## 1. Dataset and evaluation design

### Market data

| Attribute | Recorded configuration |
|---|---|
| Dataset | Binance Spot Multi-Asset Hourly 2023–2026 |
| Instruments | BNBUSDT, BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT |
| Number of assets | 5 |
| Nominal sampling interval | 1 hour |
| Raw dataset size | 160,800 OHLCV rows |
| Evaluation window | 1 April 2023 – 30 November 2026 (UTC) |
| Input fields | Timestamp, open, high, low, close, volume |

The raw row count represents source market observations. Forecast and risk evaluation counts represent samples used in their respective model-evaluation stages; they are not additional raw observations.

### Evaluation approach

The experiment uses chronological out-of-sample evaluation. The four models are compared using reported forecast-loss metrics, with tail-risk estimates evaluated separately. The values are aggregate results from this run and should not be assumed to generalize to other time periods, instruments, or market conditions.

## 2. Volatility models

| Model | Method | Research role |
|---|---|---|
| EWMA | Exponentially Weighted Moving Average | Adaptive statistical baseline that weights recent observations more heavily. |
| GJR-GARCH | Asymmetric Generalized Autoregressive Conditional Heteroskedasticity | Models volatility clustering and asymmetric shock effects. |
| XGBoost | Gradient-boosted decision trees | Learns nonlinear relationships from engineered market features. |
| Regime-XGBoost | XGBoost with market-regime information | Adds regime context to a feature-based volatility forecast. |

## 3. Out-of-sample forecast performance

**Evaluation sample:** 2,475 observations per model.

| Model | MAE ↓ | RMSE ↓ | QLIKE |
|---|---:|---:|---:|
| EWMA | 0.003926 | 0.005563 | -9.1279 |
| GJR-GARCH | 0.004081 | 0.005659 | **-9.2499** |
| XGBoost | 0.002956 | 0.005327 | -5.5245 |
| **Regime-XGBoost** | **0.002950** | **0.005318** | -5.4569 |

### Metric interpretation

- **MAE** is the average absolute difference between forecast and realized volatility. Lower values indicate smaller average absolute errors.
- **RMSE** penalizes larger forecast errors more heavily. Lower values indicate smaller root-mean-square errors.
- **QLIKE** is a loss function for volatility forecasts. Its values should be compared only when the target, scale, and implementation are consistent.

Regime-XGBoost has the lowest aggregate MAE and RMSE in this table. GJR-GARCH has the most negative numerical QLIKE value. The metrics do not identify one model as the best across every criterion.

### Relative forecast-error differences

The percentages below are calculated from the rounded MAE and RMSE values in the preceding table. They are descriptive comparisons within this benchmark.

| Comparison | MAE reduction | RMSE reduction |
|---|---:|---:|
| Regime-XGBoost vs EWMA | 24.86% | 4.40% |
| Regime-XGBoost vs GJR-GARCH | 27.71% | 6.03% |
| XGBoost vs EWMA | 24.71% | 4.24% |
| XGBoost vs GJR-GARCH | 27.57% | 5.87% |

These percentages are not evidence of statistically significant improvement for every asset or future evaluation period.

### Model Confidence Set findings

- EWMA and GJR-GARCH were retained in the Model Confidence Set for all five assets.
- The QLIKE difference between XGBoost and Regime-XGBoost was not statistically significant at the 5% level for any of the five assets.
- Other comparisons between machine-learning models and statistical baselines showed statistically significant differences in several cases. The report summary does not include the complete test-statistic and p-value table, so those values are not reproduced here.

The aggregate loss ranking and Model Confidence Set answer different questions. An aggregate ranking compares reported average losses; MCS membership identifies models that cannot be statistically eliminated under the test procedure.

## 4. Tail-risk estimates

**Evaluation sample:** 1,225 observations per model.  
**Units:** decimal-return units. The table reports mean estimates.

| Model | Mean VaR 95% | Mean VaR 99% | Mean ES 95% |
|---|---:|---:|---:|
| EWMA | 0.01043 | 0.02022 | 0.01672 |
| GJR-GARCH | 0.00942 | 0.01850 | 0.01476 |
| XGBoost | 0.01039 | 0.02150 | 0.01802 |
| Regime-XGBoost | 0.01044 | 0.02079 | 0.01709 |

- **VaR 95% / 99%** represents an estimated loss threshold at the stated confidence level.
- **ES 95%** represents expected loss severity conditional on losses exceeding the 95% VaR threshold.

These values are average model estimates. They are not realized loss rates, exception frequencies, or evidence that the forecasts are calibrated. A lower VaR or ES estimate is not automatically preferable; calibration against realized outcomes is essential.

### Backtesting evidence

The report snapshot dated 14 December 2026 does not include per-model VaR exception counts, observed breach rates, Kupiec p-values, or Christoffersen independence and conditional-coverage p-values.

Backtesting functionality was added to the application after this report snapshot, but regenerated database-backed results are not included in this document. **No conclusion about VaR backtest performance is claimed here.**

## 5. Portfolio evaluation

The report records 16 portfolio model-strategy records.

The saved set is not a complete one-to-one model/strategy grid: EWMA with the risk-targeted strategy appears twice, while EWMA with buy-and-hold is missing.

The full-run report does not provide usable net-return or maximum-drawdown values for this portfolio set. Therefore:

- No portfolio strategy performance ranking is presented.
- No portfolio outperformance claim is made.
- The count of 16 refers to saved records, not 16 distinct successful model-strategy combinations.

## 6. Stress testing

The report records five valid hypothetical stress scenarios for each of four strategies.

The saved results are associated with strategies and are not attributed to individual volatility models in the report output. Stress scenarios are deterministic sensitivity exercises; they are not forecasts of future market events.

The report snapshot does not provide a complete model-attributed impact table. It therefore does not support a conclusion that one model or strategy is the most resilient.

## 7. Data quality and research limitations

The hourly dataset has a reported median timestamp gap of approximately 61 hours. The nominal hourly source interval must not be interpreted as proof of a complete, uninterrupted hourly sequence for every asset.

This gap is material to chronological validation: adjacent observations may be separated by substantially more than one hour. It should be considered when interpreting the effective time represented by evaluation samples and any time-dependent features.

Other limitations in this report snapshot are:

1. Complete VaR backtesting statistics are not included.
2. Usable portfolio net-return and maximum-drawdown figures are unavailable.
3. The saved portfolio model-strategy set contains a duplicate and a missing combination.
4. Stress-test results are not attributed to individual volatility models.
5. The aggregate forecast metrics do not establish performance in other periods or markets.

These limitations are included to keep the conclusions aligned with the evidence available in the report.

## 8. Metric reference

| Metric | Purpose | Interpretation |
|---|---|---|
| MAE | Average absolute forecast error | Lower is better for the same target and scale. |
| RMSE | Forecast error with greater penalty for large deviations | Lower is better for the same target and scale. |
| QLIKE | Volatility forecast loss | Compare consistently defined values on the same target and scale. |
| VaR 95% / 99% | Tail-loss threshold at a confidence level | Assess calibration against realized exceptions. |
| ES 95% | Expected loss beyond the VaR 95% threshold | Assess tail severity and calibration. |
| MCS | Statistical model-comparison procedure | Membership is not a performance ranking. |
| Kupiec test | Unconditional VaR coverage | Tests whether exception frequency is consistent with the expected rate. |
| Christoffersen test | Exception independence and conditional coverage | Tests exception clustering and conditional coverage behavior. |

## Research-use statement

The results in this report describe one historical research run for the stated dataset and evaluation window. They are not live-trading results, investment advice, or a guarantee of future forecast accuracy or portfolio performance.

For the application overview, setup instructions, and workflow, see the [main project README](../README.md).
