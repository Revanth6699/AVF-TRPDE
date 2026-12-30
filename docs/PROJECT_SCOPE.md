# Project Scope and Research Principles

## 1. Project purpose

AVF-TRPDE (Adaptive Volatility Forecasting, Tail-Risk & Portfolio Decision Engine) is a quantitative-finance research system for studying the relationship between volatility forecasts, tail-risk estimates, and portfolio decisions.

Its main objective is to provide a traceable workflow in which market data can be ingested and validated, competing volatility models can be evaluated out of sample, risk estimates can be examined, and portfolio strategies can be assessed under explicit constraints and transaction-cost assumptions.

The project is a research and engineering platform. It is not intended to become a multi-tenant SaaS product, broker, or live-trading system.

## 2. Scope

| Research area | Intended capability |
|---|---|
| Market data | Preserve raw inputs, use source-specific adapters, validate observations, and retain provenance for canonical OHLCV data. |
| Volatility forecasting | Compare EWMA and GJR-GARCH statistical baselines with XGBoost and regime-aware XGBoost. |
| Forecast evaluation | Apply chronological walk-forward evaluation, MAE/RMSE/QLIKE, paired comparisons, and uncertainty analysis where implemented. |
| Tail risk | Estimate VaR and Expected Shortfall; use filtered historical simulation where appropriate; evaluate coverage and exception independence through Kupiec and Christoffersen diagnostics. |
| Portfolio research | Evaluate static and buy-and-hold baselines and forecast-driven risk targeting with position, turnover, and transaction-cost constraints. |
| Evidence and reproducibility | Preserve experiment configuration, artifacts, metrics, and research reports. |
| Research interface | Provide a focused workspace for datasets, experiments, forecasts, risk, portfolios, stress tests, and reports. |

A capability listed in scope is a project objective or implemented research area; it should not be interpreted as proof that every configuration has passed empirical validation.

## 3. Explicitly out of scope

The project does not prioritize features whose main purpose is to turn it into a commercial SaaS product:

- Subscriptions, payments, billing, or pricing tiers.
- Organization tenancy, invitations, member administration, or user roles.
- Customer onboarding, marketing pages, or public demo approval workflows.
- Broker connectivity or live trade execution.
- Additional data-provider integrations before the existing ingestion contract is reliable.
- Additional forecasting models before the current models are correctly evaluated.

A frontend and deployment are useful engineering and presentation layers, but they must not dictate the research design or take priority over quantitative correctness.

## 4. Research integrity principles

1. **Preserve source data.** Never mutate or replace a source dataset merely to fit an application schema.
2. **Maintain provenance.** Keep raw source files immutable and identify them with a checksum.
3. **Use explicit adapters.** Map provider-specific fields into a documented canonical schema.
4. **Retain metadata.** Preserve source details and document excluded fields and why they are not used as model inputs.
5. **Make data issues visible.** Do not silently drop invalid rows, duplicates, missing values, or outliers. Report them and apply explicit policies.
6. **Prevent look-ahead leakage.** Use chronological splits. Features, model fitting, regime probabilities, risk estimates, and portfolio weights must use only information available at the relevant forecast origin.
7. **Separate test data from market evidence.** Synthetic fixtures are for software verification and must be labelled separately from empirical observations.
8. **Distinguish implementation from validation.** A module is not empirically validated merely because it imports, has an API route, or passes synthetic unit tests.
9. **Support claims with evidence.** Do not claim predictive improvement or portfolio benefit without out-of-sample evidence and appropriate uncertainty analysis.
10. **Document limitations.** Dataset gaps, incomplete result sets, and missing diagnostics must be stated when they affect interpretation.

## 5. Research workflow

The intended end-to-end workflow is:

1. Acquire or upload market observations through a documented source adapter.
2. Preserve raw data and record provenance.
3. Validate schema, timestamps, OHLCV relationships, duplicates, and sampling gaps.
4. Configure the asset universe and experiment.
5. Generate forecasts using the selected statistical and machine-learning models.
6. Evaluate forecasts chronologically using consistent targets and loss measures.
7. Estimate VaR and Expected Shortfall from the selected risk methodology.
8. Compare risk estimates with realized outcomes using appropriate backtesting diagnostics.
9. Evaluate portfolio strategies with explicit constraints and transaction costs.
10. Apply hypothetical stress scenarios and produce a report that records both findings and limitations.

## 6. Definition of research readiness

A release or experiment should be described as research-ready only when the relevant evidence demonstrates that:

- Raw market data can be ingested reproducibly through a documented adapter.
- Dataset validation reports findings and stores provenance.
- Core models run through chronological walk-forward evaluation.
- Forecasts align with the correct target timestamps and horizons.
- VaR/ES estimates align with subsequent realized returns and are backtested.
- Portfolio requests correctly separate the forecast model from the portfolio strategy.
- Portfolio weights, turnover, costs, and performance calculations have mathematical tests.
- A real-market end-to-end run can be reproduced from documented commands and configuration.
- Documentation distinguishes implementation, automated tests, and empirical validation.

This is a definition of readiness, not a statement that every criterion has already been satisfied.

## 7. Engineering priorities

The project prioritizes work in the following order:

1. Correct frontend/backend contracts and broken workflows.
2. Establish immutable raw-data ingestion and provider adapters.
3. Validate the volatility and walk-forward pipeline on real market data.
4. Validate VaR/ES calculations and backtests.
5. Validate portfolio decision logic, transaction costs, and constraints.
6. Simplify the interface and publish reproducible research results.

New models or product features should not take priority over correctness in the existing research pipeline.
