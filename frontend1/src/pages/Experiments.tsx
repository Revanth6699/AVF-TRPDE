import {
  Beaker,
  Check,  
  CircleAlert,
  FlaskConical,
  BarChart3,
  Play,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  createExperiment,
  getExperiment,
  getExperiments,
  runExperiments,
  cancelExperiment,
  deleteExperiment,
} from "../api/experiments";
import { getDatasets } from "../api/datasets";
import { getForecast, type ForecastResponse } from "../api/forecasts";
import ExperimentResults, { ResearchDataView } from "../components/ExperimentResults";
import type { DatasetListItem } from "../types/api";
import type {
  ExperimentRequest,
  ExperimentResponse,
  ExperimentRunResponse,
} from "../api/experiments";

const MODELS = ["EWMA", "GJR-GARCH", "XGBoost", "Regime-XGBoost"];

const METRICS = ["MAE", "RMSE", "QLIKE"];

const RISK_MEASURES = ["VaR95", "VaR99", "ES95"];

const emptyForm: ExperimentRequest = {
  name: "",
  description: "",
  models: [],
  metrics: [],
  risk_measures: [],
  parameters: {},
  metadata: {},
};

function formatStatus(status: string) {
  return status
    .replace(/[-_]/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function StatusBadge({ status }: { status: string }) {
  const normalized = status.toLowerCase();

  return (
    <span
      className={`experiment-status ${
        normalized === "configured"
          ? "experiment-status-configured"
          : normalized === "queued"
            ? "experiment-status-queued"
            : normalized === "running"
              ? "experiment-status-running"
            : normalized === "completed" || normalized === "success"
              ? "experiment-status-success"
              : "experiment-status-error"
      }`}
    >
      <span className="experiment-status-dot" />
      {formatStatus(status)}
    </span>
  );
}

function SelectionGroup({
  label,
  values,
  selected,
  onToggle,
}: {
  label: string;
  values: string[];
  selected: string[];
  onToggle: (value: string) => void;
}) {
  return (
    <div className="experiment-selection-group">
      <div className="experiment-field-label">{label}</div>

      <div className="experiment-chip-grid">
        {values.map((value) => {
          const active = selected.includes(value);

          return (
            <button
              key={value}
              type="button"
              className={`experiment-chip ${
                active ? "experiment-chip-active" : ""
              }`}
              onClick={() => onToggle(value)}
            >
              {active && <Check size={14} />}
              {value}
            </button>
          );
        })}
      </div>
    </div>
  );
}

function ExperimentCard({
  experiment,
  selected,
  onSelect,
  onRun,
  onViewResults,
  onCancel,
  onDelete,
  isCancelling,
  isDeleting,
}: {
  experiment: ExperimentResponse;
  isCancelling: boolean;
  selected: boolean;
  onSelect: () => void;
  onRun: () => void;
  onViewResults: () => void;
  onCancel: () => void;
  onDelete: () => void;
  isDeleting: boolean;
}) {
  return (
    <article
      className={`experiment-card ${
        selected ? "experiment-card-selected" : ""
      }`}
    >
      <div className="experiment-card-top">
        <div className="experiment-card-icon">
          <FlaskConical size={19} />
        </div>

        <div className="experiment-card-heading">
          <div className="experiment-card-title-row">
            <h3>{experiment.name}</h3>
            <StatusBadge status={experiment.status} />
          </div>

          <p>{experiment.description}</p>
        </div>

        <button
          type="button"
          className="experiment-select-button"
          onClick={onSelect}
          aria-label={`Select ${experiment.name}`}
        >
          <span className={selected ? "experiment-check-active" : ""}>
            {selected ? <Check size={15} /> : null}
          </span>
        </button>
      </div>

      <div className="experiment-card-section">
        <span className="experiment-card-label">Models</span>

        <div className="experiment-tag-row">
          {experiment.models.map((model) => (
            <span className="experiment-tag" key={model}>
              {model}
            </span>
          ))}
        </div>
      </div>

      <div className="experiment-card-section">
        <span className="experiment-card-label">Forecast metrics</span>

        <div className="experiment-tag-row">
          {experiment.metrics.map((metric) => (
            <span className="experiment-tag experiment-tag-metric" key={metric}>
              {metric}
            </span>
          ))}
        </div>
      </div>

      {["queued", "running", "cancelling"].includes(experiment.status.toLowerCase()) && (
        <div className="experiment-progress-panel" aria-live="polite">
          <div className="experiment-progress-heading">
            <strong>{String(experiment.execution_result?.phase ?? (experiment.status.toLowerCase() === "queued" ? "queued" : "worker starting")).replace(/[_-]/g, " ")}</strong>
            <span>{Array.isArray(experiment.execution_result?.completed_models) ? experiment.execution_result.completed_models.length : 0}/{Number(experiment.execution_result?.total_models ?? experiment.models.length)} models</span>
          </div>
          <div className="experiment-progress-track"><span style={{ width: `${Math.min(100, Math.round(((Array.isArray(experiment.execution_result?.completed_models) ? experiment.execution_result.completed_models.length : 0) / Math.max(1, Number(experiment.execution_result?.total_models ?? experiment.models.length))) * 100))}%` }} /></div>
          <p>{String(experiment.execution_result?.message ?? (experiment.status.toLowerCase() === "queued" ? "Waiting for a worker to claim this experiment." : "Worker claimed; waiting for execution progress."))}</p>
          {typeof experiment.execution_result?.current_model === "string" && <span className="experiment-progress-current">Current model: {String(experiment.execution_result.current_model)}</span>}
          {typeof experiment.execution_result?.completed_folds === "number" && typeof experiment.execution_result?.total_folds === "number" && <span className="experiment-progress-current">Walk-forward folds: {Number(experiment.execution_result.completed_folds).toLocaleString()} / {Number(experiment.execution_result.total_folds).toLocaleString()}</span>}
          {Array.isArray(experiment.execution_result?.completed_models) && experiment.execution_result.completed_models.length > 0 && <div className="experiment-progress-models">{experiment.execution_result.completed_models.map((model) => <span key={String(model)}>{String(model)}</span>)}</div>}
        </div>
      )}

      <div className="experiment-card-footer">
        <div>
          <span className="experiment-card-label">Risk</span>
          <strong>
            {experiment.risk_measures.length
              ? experiment.risk_measures.join(" · ")
              : "None configured"}
          </strong>
        </div>

        <div className="experiment-card-actions">
          {["queued", "running"].includes(experiment.status.toLowerCase()) && !isCancelling ? (
            <button type="button" className="experiment-view-results" onClick={onCancel}>
              <Square size={14} /> {experiment.status.toLowerCase() === "queued" ? "Cancel queued" : "Stop"}
            </button>
          ) : experiment.status.toLowerCase() === "cancelling" || isCancelling ? (
            <button type="button" className="experiment-view-results" disabled>
              <RefreshCw size={14} className="spin" /> Stopping…
            </button>
          ) : ["completed", "failed", "cancelled"].includes(experiment.status.toLowerCase()) && (
            <button type="button" className="experiment-view-results" onClick={onViewResults}>
              <BarChart3 size={14} /> Results
            </button>
          )}
          <button
            type="button"
            className="experiment-view-results"
            onClick={onDelete}
            disabled={["queued", "running", "cancelling"].includes(experiment.status.toLowerCase()) || isCancelling || isDeleting}
            title="Delete experiment and all linked research results"
          >
            <Trash2 size={14} /> {isDeleting ? "Deleting…" : "Delete"}
          </button>
          <button
            type="button"
            className="experiment-run-small"
            onClick={onRun}
            disabled={["queued", "running", "cancelling"].includes(experiment.status.toLowerCase())}
          >
            <Play size={14} />
            {experiment.status.toLowerCase() === "queued" ? "Queued" : ["running", "cancelling"].includes(experiment.status.toLowerCase()) ? "In progress" : "Run"}
          </button>
        </div>
      </div>
    </article>
  );
}

export default function Experiments() {
  const [experiments, setExperiments] = useState<ExperimentResponse[]>([]);
  const [datasets, setDatasets] = useState<DatasetListItem[]>([]);
  const [datasetName, setDatasetName] = useState("");
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");

  const [showCreate, setShowCreate] = useState(false);
  const [form, setForm] = useState<ExperimentRequest>(emptyForm);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState("");

  const [selectedNames, setSelectedNames] = useState<string[]>([]);
  const [viewingResults, setViewingResults] = useState<string | null>(null);
  const [savedForecasts, setSavedForecasts] = useState<ForecastResponse[]>([]);
  const [savedForecastsLoading, setSavedForecastsLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [cancelingNames, setCancelingNames] = useState<string[]>([]);
  const [deletingNames, setDeletingNames] = useState<string[]>([]);
  const [runResult, setRunResult] =
    useState<ExperimentRunResponse | null>(null);

  async function loadExperiments(showRefresh = false) {
    try {
      if (showRefresh) {
        setRefreshing(true);
        setError("");
      }

      const response = await getExperiments();
      setExperiments((current) =>
        response.experiments.map((serverExperiment) => {
          const previous = current.find(
            (item) => item.name === serverExperiment.name,
          );
          // A poll that started before a stop request must not restore the
          // stale "running" state after the user has already requested stop.
          if (
            previous?.status.toLowerCase() === "cancelling" &&
            serverExperiment.status.toLowerCase() === "running"
          ) {
            return { ...serverExperiment, status: "cancelling", execution_result: previous.execution_result };
          }
          return serverExperiment;
        }),
      );

      setSelectedNames((current) =>
        current.filter((name) =>
          response.experiments.some(
            (experiment) => experiment.name === name,
          ),
        ),
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load experiments from the backend.",
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => {
    void loadExperiments();
    getDatasets().then((response) => setDatasets(response.datasets)).catch(() => setDatasets([]));
    const poll = window.setInterval(() => {
      void loadExperiments();
    }, 10000);
    return () => window.clearInterval(poll);
  }, []);

  const filteredExperiments = useMemo(() => {
    const query = search.trim().toLowerCase();

    if (!query) {
      return experiments;
    }

    return experiments.filter((experiment) => {
      return (
        experiment.name.toLowerCase().includes(query) ||
        experiment.description.toLowerCase().includes(query) ||
        experiment.models.some((model) =>
          model.toLowerCase().includes(query),
        ) ||
        experiment.metrics.some((metric) =>
          metric.toLowerCase().includes(query),
        )
      );
    });
  }, [experiments, search]);

  const configuredCount = experiments.filter(
    (experiment) => experiment.status.toLowerCase() === "configured",
  ).length;

  const runningCount = experiments.filter((experiment) =>
    ["running", "cancelling"].includes(experiment.status.toLowerCase()),
  ).length;

  const completedCount = experiments.filter((experiment) => {
    const status = experiment.status.toLowerCase();

    return status === "completed" || status === "success";
  }).length;

  const failedCount = experiments.filter(
    (experiment) => experiment.status.toLowerCase() === "failed",
  ).length;

  function toggleSelection(name: string) {
    setSelectedNames((current) =>
      current.includes(name)
        ? current.filter((item) => item !== name)
        : [...current, name],
    );
  }

  function toggleFormValue(
    field: "models" | "metrics" | "risk_measures",
    value: string,
  ) {
    setForm((current) => {
      const values = current[field];

      return {
        ...current,
        [field]: values.includes(value)
          ? values.filter((item) => item !== value)
          : [...values, value],
      };
    });
  }

  function updateForm(
    field: keyof ExperimentRequest,
    value:
      | string
      | string[]
      | Record<string, unknown>,
  ) {
    setForm((current) => ({
      ...current,
      [field]: value as never,
    }));
  }

  async function handleCreate(
    event: React.FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();

    if (
      !form.name.trim() ||
      !datasetName.trim() ||
      form.models.length === 0 ||
      form.metrics.length === 0
    ) {
      setCreateError(
        "Choose a registered dataset, provide a name, and select at least one model and metric.",
      );
      return;
    }

    try {
      setCreating(true);
      setCreateError("");

      const payload: ExperimentRequest = {
        ...form,
        name: form.name.trim(),
        description: form.description.trim(),
        parameters: { ...form.parameters, dataset_name: datasetName.trim() },
      };

      const response = await createExperiment(payload);

      setExperiments((current) => [...current, response]);
      setForm(emptyForm);
      setDatasetName("");
      setShowCreate(false);
    } catch (err) {
      setCreateError(
        err instanceof Error
          ? err.message
          : "Unable to create the experiment.",
      );
    } finally {
      setCreating(false);
    }
  }

  async function handleDelete(name: string) {
    const confirmed = window.confirm(
      `Delete experiment "${name}" and all linked forecasts, risk results, portfolio runs, stress results, reports and generated artifacts? This cannot be undone.`,
    );
    if (!confirmed) return;
    setDeletingNames((current) => [...current, name]);
    setError("");
    try {
      await deleteExperiment(name);
      setExperiments((current) => current.filter((item) => item.name !== name));
      setSelectedNames((current) => current.filter((item) => item !== name));
      if (viewingResults === name) setViewingResults(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Unable to delete ${name}.`);
    } finally {
      setDeletingNames((current) => current.filter((item) => item !== name));
    }
  }

  async function handleCancel(name: string) {
    if (cancelingNames.includes(name)) return;
    setCancelingNames((current) => [...current, name]);
    setError("");

    // Update this card immediately instead of waiting for the next 10-second poll.
    setExperiments((current) =>
      current.map((experiment) =>
        experiment.name === name
          ? {
              ...experiment,
              status: "cancelling",
              execution_result: { message: "Stop requested. Waiting for the current model operation to exit." },
            }
          : experiment,
      ),
    );

    try {
      const updated = await cancelExperiment(name);
      setExperiments((current) =>
        current.map((experiment) =>
          experiment.name === name ? updated : experiment,
        ),
      );
    } catch (err) {
      // Reconcile with the server before showing an error; the run may have
      // completed between the click and the cancellation request.
      try {
        const latest = await getExperiment(name);
        setExperiments((current) =>
          current.map((experiment) =>
            experiment.name === name ? latest : experiment,
          ),
        );
        if (latest.status.toLowerCase() === "running") {
          setError(err instanceof Error ? err.message : "Unable to stop the experiment.");
        }
      } catch {
        setError(err instanceof Error ? err.message : "Unable to stop the experiment.");
      }
    } finally {
      setCancelingNames((current) => current.filter((item) => item !== name));
    }
  }

  async function handleViewResults(name: string) {
    setViewingResults(name);
    setSavedForecasts([]);
    setSavedForecastsLoading(true);
    const experiment = experiments.find((item) => item.name === name);
    if (!experiment) {
      setSavedForecastsLoading(false);
      return;
    }
    const results = await Promise.all(
      experiment.models.map(async (model) => {
        try {
          return await getForecast(name, model);
        } catch {
          return null;
        }
      }),
    );
    setSavedForecasts(results.filter((item): item is ForecastResponse => item !== null));
    setSavedForecastsLoading(false);
  }

  async function handleRun(names: string[]) {
    if (names.length === 0 || running) {
      return;
    }

    try {
      setRunning(true);
      setError("");
      setRunResult(null);

      await Promise.all(names.map((name) => getExperiment(name)));
      await runExperiments({
        experiment_names: names,
      });

      // The API acknowledges the job immediately; the persisted status is
      // refreshed here and by the existing 10-second poll while it runs.
      await loadExperiments(true);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to run the selected experiments.",
      );
    } finally {
      setRunning(false);
    }
  }

  return (
    <section className="page experiments-page">
      <header className="module-header">
        <div>
          <div className="page-eyebrow">Research orchestration</div>

          <h1>Experiments</h1>

          <p className="page-description">
            Configure, inspect and execute the controlled experiments
            that evaluate the AVF-TRPDE forecasting and risk pipeline.
          </p>
        </div>

        <div className="module-header-actions">
          <button
            className="secondary-button"
            type="button"
            onClick={() => void loadExperiments(true)}
            disabled={loading || refreshing}
          >
            <RefreshCw
              size={15}
              className={refreshing ? "spin" : ""}
            />
            Refresh
          </button>

          <button
            className="primary-button"
            type="button"
            onClick={() => {
              setCreateError("");
              setShowCreate(true);
            }}
          >
            <Plus size={16} />
            New Experiment
          </button>
        </div>
      </header>

      <section className="experiment-stat-grid">
        <div className="experiment-stat-card">
          <div className="experiment-stat-icon">
            <Beaker size={18} />
          </div>
          <div>
            <span>Configured</span>
            <strong>{configuredCount}</strong>
          </div>
        </div>

        <div className="experiment-stat-card">
          <div className="experiment-stat-icon">
            <Play size={18} />
          </div>
          <div>
            <span>Running</span>
            <strong>{runningCount}</strong>
          </div>
        </div>

        <div className="experiment-stat-card">
          <div className="experiment-stat-icon">
            <Check size={18} />
          </div>
          <div>
            <span>Completed</span>
            <strong>{completedCount}</strong>
          </div>
        </div>

        <div className="experiment-stat-card">
          <div className="experiment-stat-icon">
            <CircleAlert size={18} />
          </div>
          <div>
            <span>Failed</span>
            <strong>{failedCount}</strong>
          </div>
        </div>

        <div className="experiment-stat-card experiment-stat-accent">
          <div className="experiment-stat-icon">
            <Settings2 size={18} />
          </div>
          <div>
            <span>Selected</span>
            <strong>{selectedNames.length}</strong>
          </div>
        </div>
      </section>

      {error && (
        <div className="experiment-alert experiment-alert-error">
          <CircleAlert size={17} />
          <span>{error}</span>
          <button
            type="button"
            onClick={() => setError("")}
            aria-label="Dismiss error"
          >
            <X size={15} />
          </button>
        </div>
      )}

      {runResult && (
        <div
          className={`experiment-alert ${
            runResult.all_successful
              ? "experiment-alert-success"
              : "experiment-alert-warning"
          }`}
        >
          <Check size={17} />

          <div>
            <strong>
              Experiment execution finished
            </strong>

            <span>
              {runResult.successful_count} successful ·{" "}
              {runResult.failed_count} failed ·{" "}
              {runResult.experiment_count} requested
            </span>
          </div>

          <button
            type="button"
            onClick={() => setRunResult(null)}
            aria-label="Dismiss execution result"
          >
            <X size={15} />
          </button>
        </div>
      )}

      <section className="experiment-toolbar">
        <div className="datasets-search">
          <Search size={17} />
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search experiments, models or metrics..."
          />
          {search && (
            <button
              type="button"
              onClick={() => setSearch("")}
              aria-label="Clear search"
            >
              <X size={15} />
            </button>
          )}
        </div>

        <div className="experiment-toolbar-actions">
          {selectedNames.length > 0 && (
            <button
              type="button"
              className="secondary-button"
              onClick={() => void handleRun(selectedNames)}
              disabled={running}
            >
              <Play size={15} />
              {running
                ? "Running..."
                : `Run selected (${selectedNames.length})`}
            </button>
          )}

          <span className="experiment-result-count">
            {filteredExperiments.length} experiment
            {filteredExperiments.length === 1 ? "" : "s"}
          </span>
        </div>
      </section>

      {loading ? (
        <section className="experiment-loading">
          <div className="experiment-loading-orb">
            <FlaskConical size={24} />
          </div>

          <h3>Loading experiments</h3>

          <p>
            Connecting to the AVF-TRPDE research configuration
            service.
          </p>
        </section>
      ) : filteredExperiments.length === 0 ? (
        <section className="experiment-empty">
          <div className="experiment-empty-icon">
            <FlaskConical size={28} />
          </div>

          <h2>
            {experiments.length === 0
              ? "No experiments configured"
              : "No experiments match your search"}
          </h2>

          <p>
            {experiments.length === 0
              ? "Create the first research configuration to begin an experiment."
              : "Try another experiment name, model or metric."}
          </p>

          {experiments.length === 0 && (
            <button
              type="button"
              className="primary-button"
              onClick={() => setShowCreate(true)}
            >
              <Plus size={16} />
              Create experiment
            </button>
          )}
        </section>
      ) : (
        <section className="experiment-grid">
          {filteredExperiments.map((experiment) => (
            <ExperimentCard
              key={experiment.name}
              experiment={experiment}
              selected={selectedNames.includes(experiment.name)}
              isCancelling={cancelingNames.includes(experiment.name)}
              isDeleting={deletingNames.includes(experiment.name)}
              onSelect={() => toggleSelection(experiment.name)}
              onRun={() =>
                void handleRun([experiment.name])
              }
              onViewResults={() => void handleViewResults(experiment.name)}
              onCancel={() => void handleCancel(experiment.name)}
              onDelete={() => void handleDelete(experiment.name)}
            />
          ))}
        </section>
      )}

      {viewingResults && (() => {
        const experiment = experiments.find((item) => item.name === viewingResults);
        const result = experiment?.execution_result ?? {};
        const modelResults = (result.model_results ?? {}) as Record<string, { fold_count?: number; prediction_count?: number }>;
        const riskAnalysis = (result.risk_analysis ?? {}) as Record<string, unknown>;
        return experiment ? (
          <section className="experiment-results-panel" aria-live="polite">
            <div className="experiment-results-heading">
              <div>
                <div className="page-eyebrow">EXECUTION OUTPUT</div>
                <h2>{experiment.name}</h2>
                <p>Saved out-of-sample predictions, evaluation and research interpretation.</p>
              </div>
              <button type="button" className="secondary-button" onClick={() => setViewingResults(null)}>Close results</button>
            </div>
            <div className="experiment-results-stats">
              <div><span>Dataset</span><strong>{String(result.dataset_name ?? "—")}</strong></div>
              <div><span>Research rows</span><strong>{Number(result.research_rows ?? 0).toLocaleString()}</strong></div>
              <div><span>Prediction rows</span><strong>{Number(result.prediction_rows ?? 0).toLocaleString()}</strong></div>
              <div><span>Models executed</span><strong>{Array.isArray(result.models_executed) ? result.models_executed.length : 0}</strong></div>
            </div>
            
            <ExperimentResults experimentName={experiment.name} result={result} />
            {Object.keys(riskAnalysis).length > 0 && <ResearchDataView title="Risk analysis results" data={riskAnalysis} />}
<div className="experiment-results-section">
              <h3>Model execution</h3>
              <div className="table-wrap"><table className="data-table"><thead><tr><th>Model</th><th>Walk-forward folds</th><th>Predictions</th></tr></thead><tbody>
                {Object.entries(modelResults).map(([model, values]) => <tr key={model}><td>{model}</td><td>{values.fold_count ?? "—"}</td><td>{values.prediction_count?.toLocaleString() ?? "—"}</td></tr>)}
              </tbody></table></div>
            </div>
            {savedForecastsLoading ? (
              <div className="experiment-results-note">Loading previously saved forecast records…</div>
            ) : savedForecasts.length > 0 ? (
              <div className="experiment-results-section">
                <h3>Previously saved out-of-sample forecasts</h3>
                <p className="page-description">These records are loaded independently from the experiment execution status. A cancelled or failed later attempt does not erase earlier saved forecasts.</p>
                {savedForecasts.map((forecast) => (
                  <div className="table-wrap saved-forecast-table-scroll" key={forecast.model}>
                    <h4>{forecast.model} · {forecast.observation_count.toLocaleString()} observations · {forecast.asset_count} assets</h4>
                    <table className="data-table">
                      <thead><tr><th>Target timestamp</th><th>Asset</th><th>Actual volatility</th><th>Predicted volatility</th></tr></thead>
                      <tbody>
                        {forecast.forecasts.map((point, index) => (
                          <tr key={point.timestamp + point.asset_id + index}>
                            <td>{new Date(point.timestamp).toLocaleString()}</td>
                            <td>{point.asset_id}</td>
                            <td>{point.actual_volatility == null ? "—" : point.actual_volatility.toFixed(6)}</td>
                            <td>{point.predicted_volatility.toFixed(6)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {forecast.forecasts.length > 5 && <p className="experiment-results-note">Scroll inside this table to view all {forecast.forecasts.length.toLocaleString()} saved observations.</p>}
                  </div>
                ))}
              </div>
            ) : (
              <div className="experiment-results-note">No separately persisted forecast records were found for this experiment.</div>
            )}

            <details className="experiment-results-raw"><summary>Full execution result (JSON)</summary><pre className="experiment-results-json">{JSON.stringify(result, null, 2)}</pre></details>
          </section>
        ) : null;
      })()}

      {showCreate && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              setShowCreate(false);
            }
          }}
        >
          <div
            className="modal-card experiment-create-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="create-experiment-title"
          >
            <div className="modal-header">
              <div>
                <div className="page-eyebrow">
                  Research configuration
                </div>
                <h2 id="create-experiment-title">
                  New Experiment
                </h2>
              </div>

              <button
                type="button"
                className="modal-close"
                onClick={() => setShowCreate(false)}
                aria-label="Close"
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleCreate}>
              <div className="experiment-form-body">
                <div className="experiment-form-row">
                  <label className="experiment-form-field">
                    <span>Name</span>
                    <input
                      value={form.name}
                      maxLength={100}
                      onChange={(event) =>
                        updateForm("name", event.target.value)
                      }
                      placeholder="e.g. baseline-volatility-study"
                    />
                  </label>

                  <label className="experiment-form-field">
                    <span>Description</span>
                    <input
                      value={form.description}
                      maxLength={500}
                      onChange={(event) =>
                        updateForm(
                          "description",
                          event.target.value,
                        )
                      }
                      placeholder="Describe the research experiment"
                    />
                  </label>
                </div>

                <label className="experiment-form-field">
                  <span>Registered research dataset</span>
                  <select value={datasetName} onChange={(event) => setDatasetName(event.target.value)} required>
                    <option value="">Select a dataset</option>
                    {datasets.map((dataset) => <option key={dataset.name} value={dataset.name}>{dataset.name} · {dataset.frequency} · {dataset.asset_count} assets</option>)}
                  </select>
                  {datasets.length === 0 && <small>Register a dataset before configuring an experiment.</small>}
                </label>

                <SelectionGroup
                  label="Models"
                  values={MODELS}
                  selected={form.models}
                  onToggle={(value) =>
                    toggleFormValue("models", value)
                  }
                />

                <SelectionGroup
                  label="Forecast metrics"
                  values={METRICS}
                  selected={form.metrics}
                  onToggle={(value) =>
                    toggleFormValue("metrics", value)
                  }
                />

                <SelectionGroup
                  label="Risk measures"
                  values={RISK_MEASURES}
                  selected={form.risk_measures}
                  onToggle={(value) =>
                    toggleFormValue(
                      "risk_measures",
                      value,
                    )
                  }
                />

                <div className="experiment-json-grid">
                  <label className="experiment-form-field">
                    <span>Parameters JSON</span>
                    <textarea
                      rows={5}
                      value={JSON.stringify(
                        form.parameters,
                        null,
                        2,
                      )}
                      onChange={(event) => {
                        try {
                          updateForm(
                            "parameters",
                            JSON.parse(event.target.value),
                          );
                        } catch {
                          // Keep the current valid object until JSON is valid.
                        }
                      }}
                    />
                    <small>Use step_size: 1 for consecutive daily forecast origins. To require consecutive daily FHS history, also set risk_history_mode: "consecutive_daily". This can increase runtime substantially; the default 1,000-fold budget remains unchanged when step_size is omitted.</small>
                  </label>

                  <label className="experiment-form-field">
                    <span>Metadata JSON</span>
                    <textarea
                      rows={5}
                      value={JSON.stringify(
                        form.metadata,
                        null,
                        2,
                      )}
                      onChange={(event) => {
                        try {
                          updateForm(
                            "metadata",
                            JSON.parse(event.target.value),
                          );
                        } catch {
                          // Keep the current valid object until JSON is valid.
                        }
                      }}
                    />
                  </label>
                </div>

                {createError && (
                  <div className="experiment-form-error">
                    <CircleAlert size={16} />
                    {createError}
                  </div>
                )}
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => setShowCreate(false)}
                  disabled={creating}
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  className="primary-button"
                  disabled={creating}
                >
                  {creating ? (
                    <>
                      <RefreshCw
                        size={15}
                        className="spin"
                      />
                      Creating...
                    </>
                  ) : (
                    <>
                      <Plus size={16} />
                      Create experiment
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </section>
  );
}