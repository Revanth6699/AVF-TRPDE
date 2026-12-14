# AVF-TRPDE — Research Results

This document records the measured outputs from the completed **full_research_report** for the experiment `multi-asset-hourly-benchmark-2023-2026`. Figures below belong to that run only; they are not mixed with the separate BTC/USD Bitstamp or BTCUSDT 5-minute experiments.

## 1. Benchmark and evaluation setup

| Item | Recorded value |
|---|---|
| Dataset | Binance Spot Multi-Asset Hourly 2023-2026 |
| Instruments | BNBUSDT, BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT |
| Raw dataset size | 160,800 OHLCV rows |
| Frequency | Hourly |
| Evaluation window | 2023-04-01 00:00 to 2026-11-30 23:00 UTC |
| Forecast observations | 2,475 per model |
| Tail-risk observations | 1,225 per model |
| Report status | 7 of 7 report sections completed |
| Report generated | 2026-12-14 |

The input records contain timestamp, open, high, low, close and volume for each instrument. Forecast and risk observation counts are evaluation samples, not additional raw dataset rows.

## 2. Models

Four volatility approaches were compared:

- **EWMA** — exponentially weighted moving average volatility.
- **GJR-GARCH** — asymmetric GARCH model that allows negative shocks to affect conditional volatility differently.
- **XGBoost** — gradient-boosted decision trees using engineered market features.
- **Regime-XGBoost** — XGBoost with market-regime information from the regime model.

The experiment uses chronological, out-of-sample evaluation. The reported metrics are aggregate values from the completed benchmark; they should not be read as evidence that a model will perform the same way on another period or asset universe.

## 3. Out-of-sample forecast results

Each model was evaluated on 2,475 observations.

| Model | MAE ↓ | RMSE ↓ | QLIKE |
|---|---:|---:|---:|
| EWMA | 0.003926 | 0.005563 | -9.1279 |
| GJR-GARCH | 0.004081 | 0.005659 | -9.2499 |
| XGBoost | 0.002956 | 0.005327 | -5.5245 |
| Regime-XGBoost | **0.002950** | **0.005318** | -5.4569 |

Lower MAE and RMSE indicate smaller forecast errors. In this aggregate table, Regime-XGBoost recorded the lowest MAE and RMSE, narrowly ahead of XGBoost. GJR-GARCH recorded the most negative numerical QLIKE value. QLIKE is shown as reported and is not converted into a percentage improvement.

### Forecast error differences

The following reductions are calculated from the rounded aggregate MAE and RMSE values above:

| Comparison | MAE reduction | RMSE reduction |
|---|---:|---:|
| Regime-XGBoost vs EWMA | 24.86% | 4.40% |
| Regime-XGBoost vs GJR-GARCH | 27.71% | 6.03% |
| XGBoost vs EWMA | 24.71% | 4.24% |
| XGBoost vs GJR-GARCH | 27.57% | 5.87% |

These are descriptive differences in this run, not proof of a statistically significant improvement for every asset.

### Model confidence findings

- The Model Confidence Set retained **EWMA and GJR-GARCH for all five assets**.
- The QLIKE difference between XGBoost and Regime-XGBoost was **not statistically significant at the 5% level for any of the five assets**.
- Other machine-learning versus baseline comparisons showed significant differences in several cases, but the report summary does not provide the full test-statistic and p-value table. Those values are therefore not reproduced here.

The results do not establish one universally superior model. The lowest aggregate MAE/RMSE and the model retained by a statistical confidence set answer different questions.

## 4. Tail-risk estimates

The report contains 1,225 risk observations per model. The table shows the reported mean VaR95, VaR99 and ES95 estimates in decimal-return units.

| Model | Mean VaR95 | Mean VaR99 | Mean ES95 |
|---|---:|---:|---:|
| EWMA | 0.01043 | 0.02022 | 0.01672 |
| GJR-GARCH | 0.00942 | 0.01850 | 0.01476 |
| XGBoost | 0.01039 | 0.02150 | 0.01802 |
| Regime-XGBoost | 0.01044 | 0.02079 | 0.01709 |

These are average estimated loss thresholds/severity measures from the run. They are not realized loss rates, breach frequencies or proof of calibrated risk forecasts.

**Backtesting availability:** the December 14 report used for these figures did not include the per-model VaR exception counts, observed breach rates, Kupiec p-values or Christoffersen independence/conditional-coverage p-values. Backtesting support was subsequently added to the application, but regenerated database-backed values are not available in this report snapshot. No backtest conclusion is claimed here.

## 5. Portfolio evaluation

The report recorded **16 portfolio model-strategy records**. The saved set was not a complete one-to-one model/strategy grid: EWMA with the risk-targeted strategy appeared twice, while EWMA with buy-and-hold was missing.

The full-run report did not provide usable net-return and maximum-drawdown values for this portfolio set. Consequently, this document does not rank the strategies or claim portfolio outperformance. The record count describes saved evaluations, not 16 distinct successful model-strategy combinations.

## 6. Stress testing

The report recorded **five valid hypothetical stress scenarios for each of four strategies**. These results were keyed by strategy and were not attributable to individual volatility models in the report output.

Stress scenarios are sensitivity exercises, not forecasts of future market events. The report snapshot does not provide a complete model-attributed impact table, so no strategy or model is described as the most resilient.

## 7. Data quality and interpretation

The hourly dataset's reported median timestamp gap was approximately **61 hours**. Therefore, the hourly label describes the source interval, not a guarantee of a complete uninterrupted hourly sequence for every asset. The gaps matter when interpreting chronological validation and the effective time represented by adjacent observations.

The findings above are limited to the completed report snapshot and its recorded evaluation window. They are historical research results, not live-trading performance, investment advice or a guarantee of future forecast accuracy.

## 8. Metric reference

| Metric | What it measures | Preferred direction |
|---|---|---|
| MAE | Mean absolute forecast error | Lower |
| RMSE | Root mean squared forecast error; penalizes larger errors more heavily | Lower |
| QLIKE | Loss function for volatility forecasts | Lower, interpreted on the same target and scale |
| VaR95 / VaR99 | Estimated loss threshold at 95% / 99% confidence | Calibration matters; not simply lower |
| ES95 | Average loss expected beyond the 95% VaR threshold | Calibration and tail severity matter |
| MCS | Identifies models that cannot be statistically eliminated from the confidence set | Membership is not a ranking |

