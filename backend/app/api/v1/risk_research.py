from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from scipy.stats import beta, binomtest

from backend.app.api.v1.risk import _filter_risk_points, _validate_request
from backend.app.risk.christoffersen import christoffersen_test
from backend.app.risk.kupiec import kupiec_unconditional_coverage
from backend.app.schemas.risk import RiskRequest
from backend.app.storage import storage


router = APIRouter(prefix="/risk/research", tags=["Risk Research"])


def _exact_coverage_diagnostic(exception_count: int, observation_count: int, expected_rate: float) -> dict:
    """Return finite-sample exact coverage inference and a Clopper-Pearson interval.

    Kupiec's likelihood-ratio p-value is asymptotic. When fewer than five
    exceptions are expected, its chi-square approximation can be unreliable.
    Keep that statistic for comparability, but report an exact binomial test
    and interval as the primary finite-sample diagnostic.
    """
    if observation_count <= 0 or not 0 <= exception_count <= observation_count:
        raise ValueError("Invalid exception count for exact coverage diagnostic.")
    exact = binomtest(exception_count, observation_count, expected_rate, alternative="two-sided")
    alpha = 0.05
    lower = 0.0 if exception_count == 0 else float(
        beta.ppf(alpha / 2.0, exception_count, observation_count - exception_count + 1)
    )
    upper = 1.0 if exception_count == observation_count else float(
        beta.ppf(1.0 - alpha / 2.0, exception_count + 1, observation_count - exception_count)
    )
    return {
        "exact_binomial_p_value": float(exact.pvalue),
        "exception_rate_ci_95_lower": lower,
        "exception_rate_ci_95_upper": upper,
        "finite_sample_reject_5pct": bool(exact.pvalue < alpha),
        "finite_sample_method": "two-sided exact binomial test with 95% Clopper-Pearson interval",
    }


def _save_research_record(
    *,
    experiment_name: str,
    dataset_name: str,
    model: str,
    result_type: str,
    payload: dict,
) -> None:
    report_type = f"{result_type}__{model}"
    storage.upsert_report(
        {
            "experiment_name": experiment_name,
            "dataset_name": dataset_name,
            "report_type": report_type,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sections": payload,
            "status": "completed",
        }
    )


def _load_risk_frame(request: RiskRequest) -> pd.DataFrame:
    start, end = _validate_request(request, require_model=True)
    record = storage.get_risk(request.experiment_name, request.model)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail=f"No saved risk forecasts exist for '{request.experiment_name}' / '{request.model}'.",
        )
    if record.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Risk forecasts are not complete.")
    return _filter_risk_points(record, request, start, end)


@router.post("/backtest")
def persist_var_backtest(request: RiskRequest) -> dict:
    """Run and durably save Kupiec and Christoffersen diagnostics."""
    frame = _load_risk_frame(request)
    results: list[dict] = []
    warnings: list[str] = []

    for asset_id, group in frame.groupby("asset_id", sort=True):
        group = group.sort_values("timestamp")
        actual_returns = group["actual_return"].to_numpy(dtype=float)
        if len(group) < 250:
            warnings.append(
                f"{asset_id}: only {len(group)} observations; statistical power is limited."
            )
        for confidence, column in ((0.95, "var_95"), (0.99, "var_99")):
            expected = len(group) * (1.0 - confidence)
            if expected < 5:
                warnings.append(
                    f"{asset_id} VaR{int(confidence * 100)}: only {expected:.2f} expected exceptions; "
                    "interpret asymptotic p-values cautiously."
                )
            try:
                kupiec = kupiec_unconditional_coverage(
                    actual_returns, group[column].to_numpy(dtype=float), confidence
                )
                christoffersen = christoffersen_test(
                    actual_returns, group[column].to_numpy(dtype=float), confidence
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            exact_coverage = _exact_coverage_diagnostic(
                kupiec.exception_count,
                kupiec.observation_count,
                kupiec.expected_exception_rate,
            )
            results.append(
                {
                    "asset_id": str(asset_id),
                    "model": request.model,
                    "confidence_level": confidence,
                    "measure": f"VaR{int(confidence * 100)}",
                    "observations": kupiec.observation_count,
                    "violations": kupiec.exception_count,
                    "expected_violation_rate": kupiec.expected_exception_rate,
                    "observed_violation_rate": kupiec.observed_exception_rate,
                    "violation_rate_error": kupiec.observed_exception_rate - kupiec.expected_exception_rate,
                    "statistic": kupiec.lr_statistic,
                    "p_value": kupiec.p_value,
                    "violation_rate": kupiec.observed_exception_rate,
                    "independence_statistic": christoffersen.lr_independence,
                    "independence_p_value": christoffersen.independence_p_value,
                    "conditional_coverage_statistic": christoffersen.lr_conditional_coverage,
                    "conditional_coverage_p_value": christoffersen.conditional_coverage_p_value,
                    "kupiec_lr_uc": kupiec.lr_statistic,
                    "kupiec_p_value": kupiec.p_value,
                    "kupiec_reject_5pct": kupiec.reject_null,
                    "kupiec_asymptotic_p_value": kupiec.p_value,
                    **exact_coverage,
                    "primary_coverage_p_value": (
                        exact_coverage["exact_binomial_p_value"]
                        if expected < 5 else kupiec.p_value
                    ),
                    "primary_coverage_method": (
                        exact_coverage["finite_sample_method"]
                        if expected < 5 else "Kupiec likelihood-ratio chi-square approximation"
                    ),
                    "primary_coverage_reject_5pct": (
                        exact_coverage["finite_sample_reject_5pct"]
                        if expected < 5 else kupiec.reject_null
                    ),
                    "coverage_interpretation": (
                        "inconclusive_low_expected_exceptions"
                        if expected < 5 and not exact_coverage["finite_sample_reject_5pct"]
                        else "coverage_rejected"
                        if (exact_coverage["finite_sample_reject_5pct"] if expected < 5 else kupiec.reject_null)
                        else "not_rejected"
                    ),
                    "transition_counts": {
                        "n00": christoffersen.n00,
                        "n01": christoffersen.n01,
                        "n10": christoffersen.n10,
                        "n11": christoffersen.n11,
                    },
                    "transition_probability_after_non_exception": christoffersen.transition_probability_0,
                    "transition_probability_after_exception": christoffersen.transition_probability_1,
                    "christoffersen_lr_independence": christoffersen.lr_independence,
                    "christoffersen_independence_p_value": christoffersen.independence_p_value,
                    "christoffersen_lr_conditional_coverage": christoffersen.lr_conditional_coverage,
                    "christoffersen_conditional_coverage_p_value": christoffersen.conditional_coverage_p_value,
                    "independence_reject_5pct": christoffersen.reject_independence_null,
                    "conditional_coverage_reject_5pct": christoffersen.reject_conditional_coverage_null,
                }
            )

    payload = {
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "model": request.model,
        "observation_count": len(frame),
        "asset_count": int(frame["asset_id"].nunique()),
        "results": results,
        "warnings": sorted(set(warnings)),
        "method": "Kupiec unconditional coverage and Christoffersen first-order Markov independence/conditional coverage tests",
    }
    _save_research_record(
        experiment_name=request.experiment_name,
        dataset_name=request.dataset_name,
        model=request.model or "",
        result_type="risk_backtest",
        payload=payload,
    )
    return payload


@router.post("/evaluate")
def evaluate_risk_forecasts(request: RiskRequest) -> dict:
    """Calculate proper VaR scores and ES calibration diagnostics and persist them."""
    frame = _load_risk_frame(request)
    results: list[dict] = []
    for asset_id, group in frame.groupby("asset_id", sort=True):
        group = group.sort_values("timestamp")
        losses = -group["actual_return"].to_numpy(dtype=float)
        for confidence, var_column, es_column in (
            (0.95, "var_95", "es_95"),
            (0.99, "var_99", None),
        ):
            var_forecasts = group[var_column].to_numpy(dtype=float)
            if not np.isfinite(losses).all() or not np.isfinite(var_forecasts).all():
                raise HTTPException(status_code=422, detail=f"Non-finite evaluation inputs for {asset_id}.")
            exceptions = losses > var_forecasts
            alpha = 1.0 - confidence
            quantile_score = float(
                np.mean((confidence - (losses < var_forecasts).astype(float)) * (losses - var_forecasts))
            )
            realized_rate = float(exceptions.mean())
            expected_rate = alpha
            row = {
                "asset_id": str(asset_id),
                "model": request.model,
                "confidence_level": confidence,
                "measure": f"VaR{int(confidence * 100)}",
                "observations": int(len(group)),
                "expected_exception_rate": expected_rate,
                "observed_exception_rate": realized_rate,
                "coverage_error": realized_rate - expected_rate,
                "mean_var_loss_forecast": float(np.mean(var_forecasts)),
                "mean_realized_loss": float(np.mean(losses)),
                "var_quantile_score": quantile_score,
                "exception_count": int(exceptions.sum()),
                "mean_exception_excess_loss": (
                    float(np.mean(losses[exceptions] - var_forecasts[exceptions]))
                    if exceptions.any() else None
                ),
            }
            if es_column is not None:
                es_forecasts = group[es_column].to_numpy(dtype=float)
                if not np.isfinite(es_forecasts).all():
                    raise HTTPException(status_code=422, detail=f"Non-finite ES forecasts for {asset_id}.")
                row.update(
                    {
                        "mean_es_forecast": float(np.mean(es_forecasts)),
                        "realized_tail_mean_loss": (
                            float(np.mean(losses[exceptions])) if exceptions.any() else None
                        ),
                        "es_calibration_error": (
                            float(np.mean(losses[exceptions]) - np.mean(es_forecasts[exceptions]))
                            if exceptions.any() else None
                        ),
                        "es_calibration_status": (
                            "estimable" if int(exceptions.sum()) >= 5
                            else "insufficient_exceptions"
                        ),
                    }
                )
            results.append(row)

    payload = {
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "model": request.model,
        "observation_count": len(frame),
        "asset_count": int(frame["asset_id"].nunique()),
        "results": results,
        "interpretation": {
            "var_quantile_score": "Lower is better; proper quantile (pinball) score on realized losses.",
            "coverage_error": "Observed minus expected exception rate; near zero is desirable.",
            "es_calibration_error": "Realized mean loss on VaR exceptions minus forecast ES; omitted when no exceptions occur.",
            "caution": "ES calibration is descriptive here and should not be treated as a standalone formal ES backtest.",
        },
    }
    _save_research_record(
        experiment_name=request.experiment_name,
        dataset_name=request.dataset_name,
        model=request.model or "",
        result_type="risk_evaluation",
        payload=payload,
    )
    return payload


@router.get("/{experiment_name}/{model}")
def get_saved_risk_research(experiment_name: str, model: str) -> dict:
    """Restore saved backtest and evaluation outputs after a refresh."""
    reports = storage.list_reports(experiment_name)
    prefix = (f"risk_backtest__{model}", f"risk_evaluation__{model}")
    selected = {
        str(item.get("report_type")): item.get("sections", {})
        for item in reports
        if str(item.get("report_type")) in prefix
    }
    return {
        "experiment_name": experiment_name,
        "model": model,
        "backtest": selected.get(prefix[0]),
        "evaluation": selected.get(prefix[1]),
    }
