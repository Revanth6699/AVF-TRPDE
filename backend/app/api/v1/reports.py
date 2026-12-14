from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, status

from backend.app.experiments.artifacts import ExperimentArtifactError, load_experiment_metadata
from backend.app.research.evaluation.forecast_metrics import ForecastMetricError, calculate_forecast_metrics
from backend.app.risk.christoffersen import christoffersen_test
from backend.app.risk.kupiec import kupiec_unconditional_coverage
from backend.app.api.v1.risk_research import _exact_coverage_diagnostic
from backend.app.schemas.report import ReportArtifact, ReportGenerationResult, ReportRequest, ReportResponse, ReportRunResponse, ReportSection
from backend.app.storage import RecordExistsError, storage

router = APIRouter(prefix="/reports", tags=["Reports"])


def _validate_request(request: ReportRequest) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(request.start_timestamp)
    end = pd.Timestamp(request.end_timestamp)
    if start.tzinfo is not None:
        start = start.tz_localize(None)
    if end.tzinfo is not None:
        end = end.tz_localize(None)
    if start > end:
        raise HTTPException(status_code=400, detail="start_timestamp must not be after end_timestamp.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", request.report_type):
        raise HTTPException(status_code=422, detail="report_type may contain only letters, numbers, underscores, and hyphens.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", request.experiment_name):
        raise HTTPException(status_code=422, detail="experiment_name contains unsupported path characters.")
    experiment = storage.get_experiment(request.experiment_name)
    if experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{request.experiment_name}' was not found.")
    if storage.get_dataset(request.dataset_name) is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{request.dataset_name}' was not found.")
    configured_dataset = experiment.get("parameters", {}).get("dataset_name")
    if configured_dataset and configured_dataset != request.dataset_name:
        raise HTTPException(status_code=409, detail="dataset_name does not match the registered experiment configuration.")
    return start, end


def _is_report_record(record: dict[str, Any]) -> bool:
    """Exclude internal risk/stress artifacts stored in the shared reports table.

    User-facing report registrations always persist sections as a list. Internal
    analysis snapshots may share the table but use object-shaped sections and
    must never be serialized as ReportResponse objects.
    """
    return isinstance(record.get("sections"), list)


def _report_response(record: dict[str, Any]) -> ReportResponse:
    return ReportResponse(
        experiment_name=record["experiment_name"],
        dataset_name=record["dataset_name"],
        report_type=record["report_type"],
        generated_at=record["generated_at"],
        sections=record["sections"],
        status=record["status"],
        request=record.get("request"),
    )


def _format_report_number(value: Any) -> str:
    if value is None:
        return "None"
    try:
        return f"{float(value):.8g}"
    except (TypeError, ValueError):
        return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value



def _sample_path_metrics(returns: pd.Series) -> tuple[float | None, float | None]:
    """Summarize saved return observations, including initial capital in drawdown."""
    values = pd.to_numeric(returns, errors="coerce").dropna()
    if values.empty or (values <= -1.0).any():
        return None, None
    wealth = np.concatenate(([1.0], (1.0 + values.to_numpy(dtype=float)).cumprod()))
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / running_peak - 1.0
    return float(wealth[-1] - 1.0), float(np.min(drawdowns))


def _sample_path_drawdown_details(frame: pd.DataFrame) -> tuple[float | None, str | None, str | None, str | None]:
    """Return sampled-path MDD and its observed peak, trough and recovery timestamps."""
    ordered = frame.sort_values("timestamp").reset_index(drop=True)
    values = pd.to_numeric(ordered["net_return"], errors="coerce").to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or (values <= -1.0).any():
        return None, None, None, None
    wealth = np.concatenate(([1.0], (1.0 + values).cumprod()))
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = wealth / running_peak - 1.0
    trough_index = int(np.argmin(drawdowns))
    if trough_index == 0:
        return 0.0, None, None, None
    peak_index = int(np.argmax(wealth[:trough_index + 1]))
    peak_timestamp = "initial capital" if peak_index == 0 else pd.Timestamp(ordered.loc[peak_index - 1, "timestamp"]).isoformat()
    trough_timestamp = pd.Timestamp(ordered.loc[trough_index - 1, "timestamp"]).isoformat()
    peak_value = float(wealth[peak_index])
    recovery_timestamp = None
    for index in range(trough_index + 1, len(wealth)):
        if wealth[index] >= peak_value:
            recovery_timestamp = pd.Timestamp(ordered.loc[index - 1, "timestamp"]).isoformat()
            break
    return float(drawdowns[trough_index]), peak_timestamp, trough_timestamp, recovery_timestamp


def _build_var_backtest_lines(record: dict[str, Any], frame: pd.DataFrame) -> list[str]:
    """Build reproducible VaR coverage, exception-clustering and score diagnostics."""
    lines: list[str] = []
    model = str(record.get("model", "unknown model"))
    for asset_id, group in frame.groupby("asset_id", sort=True):
        group = group.sort_values("timestamp")
        actual_returns = pd.to_numeric(group["actual_return"], errors="coerce").to_numpy(dtype=float)
        losses = -actual_returns
        for confidence, var_column in ((0.95, "var_95"), (0.99, "var_99")):
            var_forecasts = pd.to_numeric(group[var_column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(actual_returns).all() or not np.isfinite(var_forecasts).all():
                lines.append(f"- {model} / {asset_id} / VaR{int(confidence * 100)}: skipped; non-finite inputs.")
                continue
            try:
                kupiec = kupiec_unconditional_coverage(actual_returns, var_forecasts, confidence)
                christoffersen = christoffersen_test(actual_returns, var_forecasts, confidence)
                exact = _exact_coverage_diagnostic(
                    kupiec.exception_count, kupiec.observation_count, kupiec.expected_exception_rate
                )
            except (ValueError, FloatingPointError) as exc:
                lines.append(f"- {model} / {asset_id} / VaR{int(confidence * 100)}: diagnostics unavailable ({exc}).")
                continue

            expected_exceptions = kupiec.observation_count * kupiec.expected_exception_rate
            coverage_label = (
                f"exact binomial p={exact['exact_binomial_p_value']:.5g} (primary); "
                f"Kupiec LR p={kupiec.p_value:.5g} (asymptotic)"
                if expected_exceptions < 5
                else f"Kupiec LR p={kupiec.p_value:.5g}"
            )
            exceptions = actual_returns <= -var_forecasts
            quantile_score = float(np.mean(
                (confidence - (losses < var_forecasts).astype(float)) * (losses - var_forecasts)
            ))
            lines.append(
                f"- {model} / {asset_id} / VaR{int(confidence * 100)}: "
                f"{kupiec.exception_count}/{kupiec.observation_count} exceptions "
                f"({kupiec.observed_exception_rate:.3%}; expected {kupiec.expected_exception_rate:.3%}); "
                f"{coverage_label}; "
                f"Christoffersen independence p={christoffersen.independence_p_value:.5g}; "
                f"conditional-coverage p={christoffersen.conditional_coverage_p_value:.5g}; "
                f"exception transitions n01={christoffersen.n01}, n11={christoffersen.n11}; "
                f"VaR quantile score={quantile_score:.8g}."
            )
            if expected_exceptions < 5:
                lines.append(
                    f"  Finite-sample 95% exception-rate CI="
                    f"[{exact['exception_rate_ci_95_lower']:.3%}, "
                    f"{exact['exception_rate_ci_95_upper']:.3%}]; "
                    "interpret the asymptotic Kupiec p-value cautiously."
                )
            if confidence == 0.95 and "es_95" in group:
                es_forecasts = pd.to_numeric(group["es_95"], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(es_forecasts).all() and exceptions.any():
                    if int(exceptions.sum()) >= 5:
                        realized_tail_mean = float(np.mean(losses[exceptions]))
                        forecast_tail_mean = float(np.mean(es_forecasts[exceptions]))
                        lines.append(
                            f"  ES95 descriptive calibration: realized exception-tail mean="
                            f"{realized_tail_mean:.8g}; forecast ES on exception dates="
                            f"{forecast_tail_mean:.8g}; difference="
                            f"{realized_tail_mean - forecast_tail_mean:.8g}."
                        )
                    else:
                        lines.append(
                            f"  ES95 calibration not estimated: only {int(exceptions.sum())} "
                            "VaR95 exceptions; at least 5 are required."
                        )
                elif not exceptions.any():
                    lines.append("  ES95 calibration not estimated: no VaR95 exceptions.")
    return lines


def _build_sections(request: ReportRequest, start: pd.Timestamp, end: pd.Timestamp) -> list[ReportSection]:
    sections: list[ReportSection] = []
    experiment = storage.get_experiment(request.experiment_name)
    sections.append(ReportSection(
        title="Research configuration",
        content=(
            f"Experiment: {request.experiment_name}\nDataset: {request.dataset_name}\n"
            f"Configured models: {', '.join(experiment['models'])}\n"
            f"Requested evaluation period: {start.isoformat()} through {end.isoformat()}\n"
            f"Experiment status: {experiment['status']}"
        ),
        metrics={},
    ))

    if request.include_forecasts:
        lines: list[str] = []
        metrics_out: dict[str, float] = {}
        records = [item for item in storage.list_forecasts(request.experiment_name)
                   if item["dataset_name"] == request.dataset_name]
        for record in records:
            frame = pd.DataFrame(record["forecasts"])
            if frame.empty:
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
            frame = frame.loc[frame["timestamp"].between(start, end, inclusive="both")]
            if frame.empty:
                continue
            lines.append(f"- {record['model']}: {len(frame)} observations across {frame['asset_id'].nunique()} assets")
            forecast_gaps: list[float] = []
            for _, asset_group in frame.groupby("asset_id"):
                gaps = (
                    pd.to_datetime(asset_group["timestamp"])
                    .sort_values()
                    .diff()
                    .dropna()
                    .dt.total_seconds()
                    / 3600.0
                )
                forecast_gaps.extend(float(value) for value in gaps if pd.notna(value))
            if forecast_gaps:
                lines.append(
                    f"  Sampling note: median gap between saved forecast observations="
                    f"{float(np.median(forecast_gaps)):.3g} hours; metrics summarize the saved sample, "
                    "not a complete hourly forecast panel."
                )
            if {"actual_volatility", "predicted_volatility"} <= set(frame.columns):
                try:
                    values = calculate_forecast_metrics(
                        pd.to_numeric(frame["actual_volatility"], errors="coerce"),
                        pd.to_numeric(frame["predicted_volatility"], errors="coerce"),
                    ).as_dict()
                    for key, value in values.items():
                        metrics_out[f"{record['model']}_{key}"] = float(value)
                    lines.append(f"  MAE={values['mae']:.8g}, RMSE={values['rmse']:.8g}, QLIKE={values['qlike']:.8g}")
                except (ForecastMetricError, ValueError, TypeError):
                    lines.append("  Forecast metrics unavailable: stored values did not satisfy metric input requirements.")
        sections.append(ReportSection(
            title="Out-of-sample forecast evidence",
            content="\n".join(lines) if lines else "No persisted forecast results matched the selected dataset and evaluation period. Run the forecast persistence workflow first.",
            metrics=metrics_out,
        ))

    if request.include_statistical_tests:
        try:
            metadata = load_experiment_metadata(request.experiment_name)
            evaluation = metadata.get("evaluation", {})
            content = (
                "The following evaluation belongs to the complete experiment artifact; "
                "it is not recomputed for the report's selected date subset. For irregularly sampled forecast artifacts, comparisons are across consecutive saved observations, not every hourly bar.\n\n"
                + json.dumps(_json_safe(evaluation), indent=2, sort_keys=True)
            ) if evaluation else "The experiment artifact contains no evaluation or statistical-test results."
        except (ExperimentArtifactError, OSError, ValueError):
            content = "Experiment evaluation artifacts were not found. No statistical conclusion is inferred."
        sections.append(ReportSection(title="Forecast evaluation and statistical tests", content=content, metrics={}))

    if request.include_risk:
        lines = []
        backtest_lines = []
        for record in storage.list_risks(request.experiment_name):
            if record["dataset_name"] != request.dataset_name:
                continue
            frame = pd.DataFrame(record["risk_points"])
            if frame.empty:
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
            frame = frame.loc[frame["timestamp"].between(start, end, inclusive="both")]
            if frame.empty:
                continue
            lines.append(
                f"- {record['model']}: {len(frame)} risk observations across "
                f"{frame['asset_id'].nunique()} assets; "
                f"mean VaR95={pd.to_numeric(frame['var_95']).mean():.8g}; "
                f"mean VaR99={pd.to_numeric(frame['var_99']).mean():.8g}; "
                f"mean ES95={pd.to_numeric(frame['es_95']).mean():.8g}"
            )
            backtest_lines.extend(_build_var_backtest_lines(record, frame))
            gap_values: list[float] = []
            for _, asset_group in frame.groupby("asset_id"):
                gaps = (
                    pd.to_datetime(asset_group["timestamp"])
                    .sort_values()
                    .diff()
                    .dropna()
                    .dt.total_seconds()
                    / 3600.0
                )
                gap_values.extend(float(value) for value in gaps if pd.notna(value))
            if gap_values:
                lines.append(
                    f"  Sampling note: median gap between saved risk observations="
                    f"{float(np.median(gap_values)):.3g} hours; exception transitions are "
                    "evaluated across consecutive saved observations, not every intervening hour."
                )
        sections.append(ReportSection(
            title="Tail-risk estimates",
            content="\n".join(lines) if lines else "No persisted FHS VaR/ES observations matched the requested period. No risk values were generated for this report.",
            metrics={},
        ))
        sections.append(ReportSection(
            title="VaR backtesting and risk forecast evaluation",
            content=(
                "\n".join(backtest_lines)
                if backtest_lines
                else "No VaR backtesting results could be calculated because no persisted risk observations matched the requested period."
            ) + (
                "\n\nMethodology: exceptions are realized losses greater than or equal to the positive VaR loss threshold. "
                "Kupiec unconditional coverage and Christoffersen independence/conditional-coverage tests are reported. "
                "When fewer than five exceptions are expected, exact binomial coverage inference and a Clopper-Pearson interval "
                "are primary because the asymptotic chi-square approximation is weak in that finite-sample setting. "
                "VaR quantile scores are lower-is-better. Christoffersen p-values remain asymptotic and should be treated "
                "cautiously when exception counts are sparse. ES95 calibration is descriptive and is omitted when fewer than five "
                "VaR95 exceptions are available; it is not a standalone formal ES backtest."
            ),
            metrics={},
        ))

    if request.include_portfolio:
        lines = []
        portfolio_records = (
            storage.list_portfolios(request.experiment_name)
            + storage.list_portfolio_runs(request.experiment_name)
        )
        portfolio_records = [
            record for record in portfolio_records
            if record.get("dataset_name") == request.dataset_name
            and record.get("status") == "completed"
        ]
        # Older and immutable-run stores can expose the same run through both readers.
        unique_records: dict[str, dict[str, Any]] = {}
        for index, record in enumerate(portfolio_records):
            identity = str(record.get("run_id") or f"legacy-{index}")
            unique_records[identity] = record
        portfolio_records = sorted(
            unique_records.values(),
            key=lambda item: str(item.get("created_at", "")),
        )
        model_strategy_counts: dict[tuple[str, str], int] = {}
        for record in portfolio_records:
            frame = pd.DataFrame(record.get("return_series", []))
            if frame.empty or not {"timestamp", "net_return"} <= set(frame.columns):
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
            frame = frame.dropna(subset=["timestamp"])
            start_utc = pd.to_datetime(start, utc=True)
            end_utc = pd.to_datetime(end, utc=True)
            full_frame = frame.sort_values("timestamp")
            frame = full_frame.loc[full_frame["timestamp"].between(start_utc, end_utc, inclusive="both")]
            if frame.empty:
                continue

            metrics = record.get("performance", {}) or {}
            configured_model = record.get("configuration", {}).get("model")
            series_models = (
                sorted(set(frame["forecast_model"].dropna().astype(str)))
                if "forecast_model" in frame else []
            )
            if len(series_models) == 1:
                model = series_models[0]
            elif len(series_models) > 1:
                model = "mixed model provenance"
            else:
                model = configured_model or "model provenance unavailable"
            provenance_note = ""
            if configured_model and series_models and (
                len(series_models) != 1 or series_models[0] != str(configured_model)
            ):
                provenance_note = f"; WARNING configuration model={configured_model} differs from return-series provenance"
            strategy = str(record.get("strategy", "strategy unavailable"))
            model_strategy_counts[(model, strategy)] = model_strategy_counts.get((model, strategy), 0) + 1

            sampled_only = bool(metrics.get("sampled_return_path_only"))
            full_compound = metrics.get("sampled_observation_compound_return")
            # Recalculate drawdown from the immutable saved return series. Older
            # portfolio records may have null or missing drawdown fields.
            full_drawdown, peak_timestamp, trough_timestamp, recovery_timestamp = (
                _sample_path_drawdown_details(full_frame)
            )
            if sampled_only:
                if full_compound is None:
                    full_compound = metrics.get("sampled_net_compound_return")
                full_metric_label = "full-run sampled-observation"
                window_metric_label = "report-window sampled-observation"
            else:
                if full_compound is None:
                    full_compound = metrics.get("net_pnl")
                if full_drawdown is None:
                    full_drawdown = metrics.get("max_drawdown")
                full_metric_label = "full-run"
                window_metric_label = "report-window"
            window_compound, window_drawdown = _sample_path_metrics(frame["net_return"])
            gaps = full_frame["timestamp"].sort_values().diff().dropna().dt.total_seconds() / 3600.0
            median_gap = float(gaps.median()) if not gaps.empty else None
            gap_label = f"; median saved-observation gap={median_gap:.3g}h" if median_gap is not None else ""
            run_label = f", run_id={record['run_id']}" if record.get("run_id") else ""
            lines.append(
                f"- {strategy} ({model}{run_label}): {len(frame)} selected observations; "
                f"{full_metric_label} compound return={_format_report_number(full_compound)}; "
                f"{full_metric_label} max drawdown={_format_report_number(full_drawdown)}; "
                f"{window_metric_label} compound return={_format_report_number(window_compound)}; "
                f"{window_metric_label} max drawdown={_format_report_number(window_drawdown)}"
                f"{gap_label}{provenance_note}"
            )
            if full_drawdown is not None:
                recovery_label = recovery_timestamp or "not recovered by final saved observation"
                lines.append(
                    f"  Drawdown path ({strategy} / {model}): peak={peak_timestamp or 'initial capital'}; "
                    f"trough={trough_timestamp or 'initial capital'}; recovery={recovery_label}. "
                    "This is calculated across saved observations only."
                )

        if portfolio_records:
            lines.insert(
                0,
                f"Completed portfolio records matched: {len(portfolio_records)}. "
                "Each record is attributed using forecast_model in its saved return series, "
                "with configuration.model used only as a fallback."
            )
            for (model, strategy), count in sorted(model_strategy_counts.items()):
                lines.append(f"  Attribution check: {model} / {strategy}: {count} run(s).")
            expected_strategies = ("static", "buy_and_hold", "risk_targeted", "mean_variance")
            for expected_model in experiment.get("models", []):
                for expected_strategy in expected_strategies:
                    count = model_strategy_counts.get((str(expected_model), expected_strategy), 0)
                    if count != 1:
                        lines.append(
                            f"  Attribution coverage warning: {expected_model} / {expected_strategy}: "
                            f"{count} run(s); expected exactly one."
                        )
            lines.append(
                "Performance values are sampled-observation path statistics, not continuous hourly-period returns or drawdowns. "
                "The engine suppresses conventional total return and max drawdown when observation timestamps are irregular; "
                "the sampled equivalents above compound only the saved observations and must not be interpreted as intervening-hour performance."
            )
        sections.append(ReportSection(
            title="Portfolio results",
            content="\n".join(lines) if lines else "No completed portfolio result matched the requested period. Run the portfolio execution workflow first.",
            metrics={},
        ))

    if request.include_stress:
        records = storage.list_stress_results(request.experiment_name)
        lines = [
            f"- {record['strategy']}: status={record['status']}; scenarios={len(record['results'])}; "
            f"valid scenarios={record['summary'].get('valid_scenario_count')}"
            for record in records
        ]
        if lines:
            lines.append(
                "Stress scenario results use the complete portfolio return series and are not restricted to the report date subset."
            )
            lines.append(
                "Attribution limitation: persisted stress results are keyed by strategy and do not include a portfolio run ID or forecast-model field. "
                "They must not be interpreted as separate stress results for each forecast model."
            )
        sections.append(ReportSection(
            title="Stress-test results",
            content="\n".join(lines) if lines else "No persisted stress-test results were found. Run POST /stress/run after portfolio execution.",
            metrics={},
        ))

    sections.append(ReportSection(
        title="Interpretation and limitations",
        content=(
            "This report summarizes persisted outputs and distinguishes continuous-period statistics from sampled-observation path statistics. "
            "Irregularly spaced portfolio returns are not annualized or presented as continuous hourly performance. "
            "VaR coverage, exception-independence and conditional-coverage tests are calculated from saved risk forecasts; "
            "finite-sample exact coverage inference is used when fewer than five exceptions are expected. "
            "ES calibration is descriptive, not a standalone formal ES test. The report does not infer model superiority "
            "or economic significance without supporting evidence. Portfolio and stress statistics are historical sample results, "
            "not guarantees of future performance."
        ),
        metrics={},
    ))
    return sections


def _write_artifacts(request: ReportRequest, generated_at: datetime, sections: list[ReportSection]) -> list[ReportArtifact]:
    root = Path(os.environ.get("AVF_REPORT_OUTPUT_DIR", Path(__file__).resolve().parents[4])).resolve()
    directory = root / "reports" / request.experiment_name
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{request.report_type}.json"
    markdown_path = directory / f"{request.report_type}.md"
    payload = {
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "report_type": request.report_type,
        "generated_at": generated_at.isoformat(),
        "period": {"start": request.start_timestamp.isoformat(), "end": request.end_timestamp.isoformat()},
        "sections": [section.model_dump() for section in sections],
    }
    json_temp = json_path.with_suffix(".json.tmp")
    markdown_temp = markdown_path.with_suffix(".md.tmp")
    with json_temp.open("w", encoding="utf-8") as file:
        json.dump(_json_safe(payload), file, ensure_ascii=False, indent=2, allow_nan=False)
    markdown = [
        f"# {request.report_type.replace('_', ' ').title()}",
        "",
        f"- Experiment: {request.experiment_name}",
        f"- Dataset: {request.dataset_name}",
        f"- Generated: {generated_at.isoformat()}",
        f"- Period: {request.start_timestamp.isoformat()} to {request.end_timestamp.isoformat()}",
        "",
    ]
    for section in sections:
        markdown.extend([f"## {section.title}", "", section.content, ""])
        if section.metrics:
            markdown.extend(["| Metric | Value |", "|---|---:|"])
            markdown.extend([f"| {key} | {value:.10g} |" for key, value in section.metrics.items()])
            markdown.append("")
    with markdown_temp.open("w", encoding="utf-8") as file:
        file.write("\n".join(markdown))
    json_temp.replace(json_path)
    markdown_temp.replace(markdown_path)
    storage.upload_experiment_artifact(
        request.experiment_name, f"{request.report_type}.json", json_path.read_bytes(),
    )
    storage.upload_experiment_artifact(
        request.experiment_name, f"{request.report_type}.md", markdown_path.read_bytes(),
    )
    return [
        ReportArtifact(path=str(json_path.relative_to(root)), artifact_type="json", size_bytes=json_path.stat().st_size),
        ReportArtifact(path=str(markdown_path.relative_to(root)), artifact_type="markdown", size_bytes=markdown_path.stat().st_size),
    ]


@router.post("", response_model=ReportResponse, status_code=status.HTTP_201_CREATED)
def create_report(request: ReportRequest) -> ReportResponse:
    _validate_request(request)
    if storage.get_report(request.experiment_name, request.report_type) is not None:
        raise HTTPException(status_code=409, detail="A report with this experiment and report_type already exists.")
    record = {
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "report_type": request.report_type,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sections": [],
        "status": "requested",
        "request": request.model_dump(mode="json"),
    }
    try:
        storage.save_report(record)
    except RecordExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _report_response(record)


@router.get("", response_model=list[ReportResponse])
def list_reports() -> list[ReportResponse]:
    """Return every persisted report so the UI can restore its register after reload."""
    return [
        _report_response(record)
        for record in storage.list_reports()
        if _is_report_record(record)
    ]


@router.get("/{experiment_name}", response_model=ReportResponse)
def get_report(experiment_name: str, report_type: str | None = None) -> ReportResponse:
    records = [
        record for record in storage.list_reports(experiment_name)
        if _is_report_record(record)
    ]
    if report_type is not None:
        record = storage.get_report(experiment_name, report_type)
        if record is None or not _is_report_record(record):
            raise HTTPException(status_code=404, detail="Report was not found.")
        return _report_response(record)
    if not records:
        raise HTTPException(status_code=404, detail="No report was found for this experiment.")
    if len(records) > 1:
        raise HTTPException(status_code=409, detail="Multiple report types exist; supply report_type.")
    return _report_response(records[0])


@router.post("/run", response_model=ReportRunResponse)
def run_report(request: ReportRequest) -> ReportRunResponse:
    start, end = _validate_request(request)
    generated_at = datetime.now(timezone.utc)
    sections = _build_sections(request, start, end)
    try:
        artifacts = _write_artifacts(request, generated_at, sections)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Report artifact could not be written.") from exc
    record = {
        "experiment_name": request.experiment_name,
        "dataset_name": request.dataset_name,
        "report_type": request.report_type,
        "generated_at": generated_at.isoformat(),
        "sections": [section.model_dump() for section in sections],
        "status": "completed",
        "request": request.model_dump(mode="json"),
    }
    storage.upsert_report(record)
    return ReportRunResponse(
        experiment_name=request.experiment_name,
        status="completed",
        reports=[ReportGenerationResult(report_type=request.report_type, status="completed", artifacts=artifacts)],
        conclusion=None,
    )
