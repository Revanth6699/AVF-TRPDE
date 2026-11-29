# Project scope

## Purpose

AVF-TRPDE exists to demonstrate a defensible quantitative-finance research workflow: volatility forecasting, tail-risk evaluation and portfolio decisions driven by forecast risk. It is not intended to become a multi-tenant SaaS product.

## In scope

| Area | Required outcome |
|---|---|
| Market data | Immutable raw inputs, source-specific adapters, validation, provenance and canonical OHLCV observations |
| Volatility | EWMA and GJR-GARCH statistical baselines; XGBoost as an ML model; regime-aware XGBoost as an extension |
| Evaluation | Chronological walk-forward forecasts, MAE/RMSE/QLIKE, paired comparisons and uncertainty estimates |
| Tail risk | VaR, Expected Shortfall, FHS where appropriate, Kupiec coverage and Christoffersen independence diagnostics |
| Portfolio engine | Static and buy-and-hold baselines, forecast-driven risk targeting, position/turnover constraints and transaction costs |
| Evidence | Reproducible experiment configuration, stored artifacts, metrics and honest reports |
| Interface | A small research workspace for datasets, experiments, forecasts, risk, portfolios and reports |

## Out of scope

Do not add or maintain features whose primary purpose is to turn this into a commercial SaaS product:

- subscriptions, payments, billing or pricing tiers;
- organization tenancy, invitations, member administration or user roles;
- customer onboarding, marketing pages or public demo approval workflows;
- broker connectivity or live trade execution;
- many data-provider integrations before the existing ingestion contract is reliable;
- additional forecasting models before the existing models are correctly evaluated.

Deployment and a frontend remain useful presentation and engineering layers, but they must not dictate the research design or consume more effort than the quantitative work.

## Research rules

1. Never mutate or replace a source dataset to fit an application schema.
2. Keep raw source files immutable and identify them by a checksum.
3. Implement provider-specific adapters that map source fields into a documented canonical schema.
4. Preserve source metadata and provenance; document any excluded fields and why they are not used by the research model.
5. Do not silently drop invalid rows, duplicates, missing values or outliers. Report them and apply explicit policies.
6. Use chronological splits. Features, model fitting, regime probabilities, risk estimates and portfolio weights must use only information available at the relevant forecast origin.
7. Keep synthetic fixtures clearly labelled and isolated from empirical research data.
8. A module is not considered validated because it imports, has an API route, or passes synthetic unit tests.
9. Do not claim predictive improvement or portfolio benefit without out-of-sample evidence and appropriate uncertainty analysis.

## Definition of done

A project release is research-ready only when:

- a raw market dataset can be ingested reproducibly through a documented adapter;
- dataset validation reports its findings and stores provenance;
- each core model runs through chronological walk-forward evaluation;
- forecasts are aligned to the correct target timestamps and horizons;
- VaR/ES estimates are aligned to subsequent realized returns and backtested;
- portfolio requests correctly separate the forecast model from the portfolio strategy;
- portfolio weights, turnover, costs and performance calculations have mathematical tests;
- a real-market end-to-end run can be reproduced from documented commands and configuration;
- the README distinguishes implementation, automated tests and empirical validation.

## Priority order

1. Fix incorrect frontend/backend contracts and broken workflows.
2. Establish immutable raw-data ingestion and provider adapters.
3. Validate the volatility and walk-forward pipeline on real market data.
4. Validate VaR/ES calculations and backtests.
5. Validate the portfolio decision engine and cost/constraint behavior.
6. Simplify the interface and publish reproducible research results.

No new model or product feature should jump ahead of these priorities.
