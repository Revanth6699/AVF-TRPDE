import {
  BarChart3,
  CheckCircle2,
  CircleDollarSign,
  Database,
  Layers3,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  TrendingUp,
  Trash2,
  WalletCards,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";


import {
  createPortfolio,
  listPortfolios,
  comparePortfolios,
  deletePortfolio,
  type PortfolioRequest,
  type PortfolioResponse,
  type PortfolioComparisonResponse,
  type PortfolioStrategy,
  type ForecastModel,
} from "../api/portfolios";

type PortfolioRecord = PortfolioResponse;

const PORTFOLIO_STRATEGIES: PortfolioStrategy[] = [
  "static",
  "buy_and_hold",
  "risk_targeted",
  "mean_variance",
];

const FORECAST_MODELS: ForecastModel[] = [
  "EWMA",
  "GJR-GARCH",
  "XGBoost",
  "Regime-XGBoost",
];

const EMPTY_FORM: PortfolioRequest = {
  experiment_name: "",
  dataset_name: "",
  strategy: "risk_targeted",
  model: "EWMA",
  assets: [],
  start_timestamp: "",
  end_timestamp: "",
  volatility_target: 0.1,
  max_position: 1,
  max_turnover: 1,
  transaction_cost: 0,
  risk_aversion: 0.06,
};

function formatNumber(value: number | null | undefined) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("en-IN", { maximumFractionDigits: 4 }).format(value);
}

function formatDate(value: string) {
  if (!value) return "—";

  // API timestamps are UTC. Treat legacy naive ISO values as UTC as well.
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value : `${value}Z`;
  const date = new Date(normalized);

  if (Number.isNaN(date.getTime())) return value;

  return new Intl.DateTimeFormat("en-GB", {
    timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC",
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).format(date);
}

function localTimeZoneLabel() {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || "your local timezone";
}

function toUtcIso(localDateTime: string) {
  const date = new Date(localDateTime);
  if (Number.isNaN(date.getTime())) {
    throw new Error("Enter valid start and end timestamps.");
  }
  return date.toISOString();
}

function statusLabel(status: string) {
  return status
    .replace(/[-_]/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export default function Portfolios() {
  const [records, setRecords] = useState<PortfolioRecord[]>([]);
  const [form, setForm] = useState<PortfolioRequest>(EMPTY_FORM);
  const [assetInput, setAssetInput] = useState("");
  const [search, setSearch] = useState("");
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [selected, setSelected] = useState<PortfolioRecord | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [comparison, setComparison] = useState<PortfolioComparisonResponse | null>(null);
  const [comparing, setComparing] = useState(false);
  const [deleting, setDeleting] = useState(false);

  async function handleDeleteSelected() {
    if (!selected) return;
    const label = `${selected.experiment_name} / ${selected.strategy.replaceAll("_", " ")}`;
    if (!window.confirm(`Delete portfolio record "${label}"? This removes its saved positions and return series. This cannot be undone.`)) return;
    try {
      setDeleting(true);
      setError("");
      await deletePortfolio(selected);
      const identity = selected.run_id || `${selected.experiment_name}-${selected.strategy}`;
      const remaining = records.filter((item) => (item.run_id || `${item.experiment_name}-${item.strategy}`) !== identity);
      setRecords(remaining);
      setSelected(remaining[0] ?? null);
    } catch (requestError) {
      const value = requestError as { response?: { data?: { detail?: string } }; message?: string };
      setError(value.response?.data?.detail || value.message || "Unable to delete this portfolio record.");
    } finally {
      setDeleting(false);
    }
  }

  useEffect(() => {
    let active = true;
    listPortfolios()
      .then((saved) => {
        if (!active) return;
        setRecords(saved);
        if (saved.length > 0) setSelected(saved[0]);
      })
      .catch((requestError) => {
        if (!active) return;
        const value = requestError as { response?: { data?: { detail?: string } }; message?: string };
        setError(value.response?.data?.detail || value.message || "Unable to restore saved portfolio results.");
      });
    return () => { active = false; };
  }, []);

  const filteredRecords = useMemo(() => {
    const query = search.trim().toLowerCase();

    if (!query) return records;

    return records.filter((record) =>
      [
        record.experiment_name,
        record.dataset_name,
        record.strategy,
        record.status,
      ]
        .join(" ")
        .toLowerCase()
        .includes(query),
    );
  }, [records, search]);

  const acceptedCount = records.filter(
    (record) => record.status.toLowerCase() === "accepted",
  ).length;

  const completedCount = records.filter(
    (record) =>
      record.status.toLowerCase() === "completed" ||
      record.status.toLowerCase() === "complete",
  ).length;

  const totalAssets = records.reduce(
    (total, record) => total + record.asset_count,
    0,
  );

  function openModal() {
    setError("");
    setForm(EMPTY_FORM);
    setAssetInput("");
    setIsModalOpen(true);
  }

  function closeModal() {
    if (loading) return;
    setIsModalOpen(false);
  }

  function addAsset() {
    const asset = assetInput.trim().toUpperCase();

    if (!asset) return;

    if (!form.assets.includes(asset)) {
      setForm((current) => ({
        ...current,
        assets: [...current.assets, asset],
      }));
    }

    setAssetInput("");
  }

  function removeAsset(asset: string) {
    setForm((current) => ({
      ...current,
      assets: current.assets.filter((item) => item !== asset),
    }));
  }

  function handleAssetKeyDown(
    event: React.KeyboardEvent<HTMLInputElement>,
  ) {
    if (event.key === "Enter") {
      event.preventDefault();
      addAsset();
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");

    if (!form.experiment_name.trim()) {
      setError("Experiment name is required.");
      return;
    }

    if (!form.dataset_name.trim()) {
      setError("Dataset name is required.");
      return;
    }

    if (form.assets.length === 0) {
      setError("Add at least one asset.");
      return;
    }

    if (!form.start_timestamp || !form.end_timestamp) {
      setError("Start and end timestamps are required.");
      return;
    }

    setLoading(true);

    try {
      const payload = {
        ...form,
        experiment_name: form.experiment_name.trim(),
        dataset_name: form.dataset_name.trim(),
        // datetime-local values represent the browser's local wall clock.
        // Send an explicit UTC instant so the API can compare against UTC market data.
        start_timestamp: toUtcIso(form.start_timestamp),
        end_timestamp: toUtcIso(form.end_timestamp),
      };
      const response = await createPortfolio(payload);

      setRecords((current) => [response, ...current]);
      setSelected(response);
      setIsModalOpen(false);
    } catch (requestError) {
      const value = requestError as { response?: { data?: { detail?: string } }; message?: string };
      setError(value.response?.data?.detail || value.message || "Unable to create portfolio analysis.");
    } finally {
      setLoading(false);
    }
  }

  async function handleCompareStrategies() {
    setError("");
    if (!form.experiment_name.trim() || !form.dataset_name.trim() || !form.assets.length || !form.start_timestamp || !form.end_timestamp) {
      setError("Complete the experiment, dataset, asset universe and date range before comparing strategies.");
      return;
    }
    if (form.strategy === "mean_variance" && (!Number.isFinite(form.risk_aversion) || form.risk_aversion < 0.01 || form.risk_aversion > 0.11 || Math.round(form.risk_aversion * 100) !== form.risk_aversion * 100)) {
      setError("Risk aversion must be between 0.01 and 0.11 in increments of 0.01.");
      return;
    }
    setComparing(true);
    try {
      const result = await comparePortfolios({
        ...form,
        experiment_name: form.experiment_name.trim(),
        dataset_name: form.dataset_name.trim(),
        start_timestamp: toUtcIso(form.start_timestamp),
        end_timestamp: toUtcIso(form.end_timestamp),
      });
      setComparison(result);
      setIsModalOpen(false);
    } catch (requestError) {
      const value = requestError as { response?: { data?: { detail?: string } }; message?: string };
      setError(value.response?.data?.detail || value.message || "Unable to compare portfolio strategies.");
    } finally {
      setComparing(false);
    }
  }

  return (
    <div className="portfolio-page">
      <section className="page-hero portfolio-hero">
        <div>
          <div className="eyebrow">PORTFOLIO RESEARCH</div>

          <h1>Portfolios</h1>

          <p>
            Configure risk-targeted portfolio experiments, inspect registered
            strategies, and review portfolio outputs produced by the research
            pipeline.
          </p>
        </div>

        <div className="page-hero-actions">
          <button
            className="secondary-button"
            type="button"
            onClick={() => setSelected(null)}
          >
            <RefreshCw size={15} />
            Reset view
          </button>

          <button
            className="primary-button"
            type="button"
            onClick={openModal}
          >
            <Plus size={16} />
            New portfolio
          </button>
        </div>
      </section>

      <section className="stat-grid portfolio-stat-grid">
        <article className="stat-card">
          <div className="stat-icon stat-icon-teal">
            <WalletCards size={18} />
          </div>

          <div>
            <span>REGISTERED</span>
            <strong>{records.length}</strong>
          </div>
        </article>

        <article className="stat-card">
          <div className="stat-icon stat-icon-violet">
            <Play size={18} />
          </div>

          <div>
            <span>ACCEPTED</span>
            <strong>{acceptedCount}</strong>
          </div>
        </article>

        <article className="stat-card">
          <div className="stat-icon stat-icon-green">
            <CheckCircle2 size={18} />
          </div>

          <div>
            <span>COMPLETED</span>
            <strong>{completedCount}</strong>
          </div>
        </article>

        <article className="stat-card">
          <div className="stat-icon stat-icon-blue">
            <Database size={18} />
          </div>

          <div>
            <span>ASSET SLOTS</span>
            <strong>{totalAssets}</strong>
          </div>
        </article>
      </section>

      {comparison && (
        <section className="surface portfolio-comparison-panel">
          <div className="section-heading">
            <div><span className="section-kicker">BACKEND STRATEGY COMPARISON</span><h2>Portfolio results</h2></div>
            <span>{comparison.observation_count.toLocaleString()} observations · {comparison.asset_count} assets</span>
          </div>
          <div className="table-wrap"><table className="data-table">
            <thead><tr><th>Strategy</th><th>Total return</th><th>Volatility</th><th>Sharpe</th><th>Max drawdown</th><th>VaR 95</th><th>ES 95</th><th>Turnover</th><th>Costs</th></tr></thead>
            <tbody>{comparison.strategies.map((item) => <tr key={item.strategy}><td>{item.strategy}</td><td>{item.total_return === null ? "—" : `${(item.total_return * 100).toFixed(2)}%`}</td><td>{item.volatility === null ? "—" : item.volatility.toFixed(4)}</td><td>{item.sharpe === null ? "—" : item.sharpe.toFixed(3)}</td><td>{item.max_drawdown === null ? "—" : `${(item.max_drawdown * 100).toFixed(2)}%`}</td><td>{item.var_95.toFixed(4)}</td><td>{item.es_95.toFixed(4)}</td><td>{item.turnover.toFixed(3)}</td><td>{item.transaction_costs.toFixed(4)}</td></tr>)}</tbody>
          </table></div>
          <p className="forecast-scope-hint">These are historical backtest outputs returned by the portfolio engine, not expected returns.</p>
        </section>
      )}

      <section className="portfolio-toolbar">
        <div className="search-field">
          <Search size={17} />
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search experiments, datasets or strategies..."
          />
        </div>

        <div className="toolbar-meta">
          <SlidersHorizontal size={15} />
          <span>
            {filteredRecords.length}{" "}
            {filteredRecords.length === 1 ? "portfolio" : "portfolios"}
          </span>
        </div>
      </section>

      <section className="portfolio-workspace">
        <div className="portfolio-list-panel">
          <div className="section-heading">
            <div>
              <div className="section-kicker">PORTFOLIO REGISTER</div>
              <h2>Research portfolios</h2>
            </div>
          </div>

          {filteredRecords.length === 0 ? (
            <div className="portfolio-empty-state">
              <div className="empty-icon">
                <WalletCards size={23} />
              </div>

              <h3>No portfolio analyses registered</h3>

              <p>
                Configure an experiment, strategy, asset universe, risk target
                and portfolio constraints to register a portfolio analysis.
              </p>

              <button
                className="primary-button"
                type="button"
                onClick={openModal}
              >
                <Plus size={16} />
                Configure portfolio
              </button>
            </div>
          ) : (
            <div className="portfolio-record-list">
              {filteredRecords.map((record) => (
                <button
                  className={`portfolio-record ${
                    (selected?.run_id && record.run_id
                      ? selected.run_id === record.run_id
                      : selected?.experiment_name === record.experiment_name &&
                        selected?.strategy === record.strategy)
                      ? "portfolio-record-selected"
                      : ""
                  }`}
                  key={record.run_id || `${record.experiment_name}-${record.strategy}`}
                  type="button"
                  onClick={() => setSelected(record)}
                >
                  <div className="portfolio-record-icon">
                    <TrendingUp size={18} />
                  </div>

                  <div className="portfolio-record-main">
                    <div className="portfolio-record-title">
                      <strong>{record.experiment_name}</strong>

                      <span
                        className={`portfolio-status portfolio-status-${record.status.toLowerCase()}`}
                      >
                        {statusLabel(record.status)}
                      </span>
                    </div>

                    <span className="portfolio-record-subtitle">
                      {record.dataset_name} · {record.strategy.replaceAll("_", " ")} · {record.model ?? "Model unavailable"}
                    </span>

                    <div className="portfolio-record-meta">
                      <span>{record.asset_count} assets</span>
                      <span>{record.observation_count} observations</span>
                    </div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <aside className="portfolio-context-panel">
          <div className="context-heading">
            <div className="context-icon">
              <ShieldCheck size={18} />
            </div>

            <div>
              <div className="section-kicker">PORTFOLIO CONTEXT</div>
              <h3>Research specification</h3>
            </div>
          </div>

          {selected ? (
            <>
              <div className="portfolio-delete-action">
                <button type="button" className="portfolio-delete-button" onClick={() => void handleDeleteSelected()} disabled={deleting}>
                  <Trash2 size={15} /> {deleting ? "Deleting portfolio…" : "Delete selected portfolio"}
                </button>
              </div>

              <div className="context-rows">
                <ContextRow
                  label="Experiment"
                  value={selected.experiment_name}
                />

                <ContextRow
                  label="Dataset"
                  value={selected.dataset_name}
                />

                <ContextRow
                  label="Strategy"
                  value={selected.strategy.replaceAll("_", " ")}
                />

                <ContextRow
                  label="Assets"
                  value={String(selected.asset_count)}
                />

                <ContextRow
                  label="Observations"
                  value={String(selected.observation_count)}
                />

                <ContextRow
                  label="Status"
                  value={statusLabel(selected.status)}
                />
                <ContextRow label="Run ID" value={selected.run_id || "Legacy saved run"} />
                <ContextRow label="Created" value={selected.created_at ? formatDate(selected.created_at) : "Legacy record"} />
                <ContextRow label="Transaction cost rate" value={selected.configuration?.transaction_cost_rate !== undefined ? String(selected.configuration.transaction_cost_rate) : "Not recorded"} />
                <ContextRow label="Annualization periods/year" value={selected.configuration?.periods_per_year !== undefined ? String(selected.configuration.periods_per_year) : String(selected.performance?.periods_per_year ?? "Not recorded")} />
                {selected.performance?.input_date_count !== undefined && (
                  <ContextRow label="Input dates" value={String(selected.performance.input_date_count)} />
                )}
                {selected.performance?.warmup_date_count !== undefined && (
                  <ContextRow label="Warm-up dates excluded" value={String(selected.performance.warmup_date_count)} />
                )}
                {selected.performance?.executed_date_count !== undefined && (
                  <ContextRow label="Executed dates" value={String(selected.performance.executed_date_count)} />
                )}
              </div>

              <div className="context-note">
                <CheckCircle2 size={15} />
                <span>
                  Portfolio observations are displayed exactly as returned by
                  the backend.
                </span>
              </div>
              {Number(selected.performance?.sampled_return_path_only ?? 0) === 1 && (
                <div className="form-error">
                  Forecasts are sampled every {Number(selected.performance?.sampling_gap_multiple ?? 0).toFixed(1)} dataset bars. These are isolated single-bar returns, not a continuous portfolio return path. Total return, CAGR, P&amp;L and maximum drawdown are therefore withheld; sample-compounded diagnostics are shown separately. Annualized volatility and Sharpe/Sortino use the registered dataset bar frequency.
                </div>
              )}
              {selected.strategy === "risk_targeted" &&
                selected.performance?.mean_forecasted_annualized_volatility === undefined && (
                  <div className="form-error">
                    This is a legacy Risk Targeted run created before the annualized-frequency correction.
                    Its saved weights do not validate the configured annualized volatility target. Create
                    a new run after this fix is deployed.
                  </div>
                )}
              {selected.asset_count === 1 && (
                <div className="context-note">
                  This is a single-asset run. It validates exposure and risk calculations, but does not test diversification or multi-asset optimization.
                </div>
              )}
              {selected.strategy === "mean_variance" && selected.asset_count < 2 && (
                <div className="form-error">
                  This saved run used one asset. Its 100% allocation is forced by the fully-invested
                  constraint; it does not demonstrate multi-asset optimization.
                </div>
              )}
              {Number(selected.performance?.warmup_date_count ?? 0) > 0 && (
                <div className="context-note">
                  {selected.performance.warmup_date_count} initial dates were excluded while building
                  strictly prior covariance history. This warm-up avoids look-ahead.
                </div>
              )}

              {selected.performance && Object.keys(selected.performance).length > 0 && (
                <div className="portfolio-position-preview">
                  <div className="section-kicker">PORTFOLIO EVALUATION</div>
                  <div className="position-list">
                    {[
                      ["Total return", "total_return"],
                      ["Sample-compounded return (diagnostic only)", "sampled_observation_compound_return"],
                      ["Sampled max drawdown (diagnostic only)", "sampled_observation_max_drawdown"],
                      ["Annualized return", "annualized_return"],
                      ["Annualized volatility", "annualized_volatility"],
                      ["Annualized forecast volatility", "mean_forecasted_annualized_volatility"],
                      ["Annualized volatility target", "volatility_target_annualized"],
                      ["Sharpe ratio", "sharpe_ratio"],
                      ["Sortino ratio", "sortino_ratio"],
                      ["Maximum drawdown", "max_drawdown"],
                      ["VaR 95%", "var_95"],
                      ["VaR 99%", "var_99"],
                      ["Expected shortfall 95%", "es_95"],
                      ["Total turnover", "total_turnover"],
                      ["Transaction costs", "total_transaction_cost"],
                      ["Transaction cost rate", "transaction_cost_rate"],
                      ["Annualization periods/year", "periods_per_year"],
                      ["Gross P&L", "gross_pnl"],
                      ["Net P&L", "net_pnl"],
                    ].map(([label, key]) => (
                      <div className="position-row" key={key}>
                        <span>{label}</span>
                        <strong>{formatNumber(selected.performance[key] ?? null)}</strong>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="portfolio-position-preview">
                <div className="section-kicker">POSITIONS</div>

                {selected.positions.length === 0 ? (
                  <div className="mini-empty">
                    <CircleDollarSign size={16} />
                    <span>
                      No portfolio positions have been produced yet.
                    </span>
                  </div>
                ) : (
                  <div className="position-list">
                    {selected.positions.slice(0, 8).map((position) => (
                      <div
                        className="position-row"
                        key={`${position.timestamp}-${position.asset_id}`}
                      >
                        <span>{position.asset_id}</span>
                        <strong>{formatNumber(position.weight)}</strong>
                        <small>{formatDate(position.timestamp)}</small>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="context-empty">
              <Layers3 size={23} />

              <h4>Select a portfolio</h4>

              <p>
                Registered portfolio specifications and generated positions
                will appear here.
              </p>
            </div>
          )}
        </aside>
      </section>

      {isModalOpen && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              closeModal();
            }
          }}
        >
          <div
            className="portfolio-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="portfolio-modal-title"
          >
            <div className="modal-header">
              <div>
                <div className="section-kicker">PORTFOLIO CONFIGURATION</div>
                <h2 id="portfolio-modal-title">
                  Configure portfolio analysis
                </h2>
                <p>
                  Define the research context, risk target and portfolio
                  constraints.
                </p>
              </div>

              <button
                className="modal-close"
                type="button"
                onClick={closeModal}
                aria-label="Close"
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="modal-body">
                <div className="form-grid">
                  <label className="form-field">
                    <span>EXPERIMENT NAME</span>
                    <input
                      value={form.experiment_name}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          experiment_name: event.target.value,
                        }))
                      }
                      placeholder="e.g. AVF_TEST_001"
                    />
                  </label>

                  <label className="form-field">
                    <span>DATASET NAME</span>
                    <input
                      value={form.dataset_name}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          dataset_name: event.target.value,
                        }))
                      }
                      placeholder="e.g. NIFTY50"
                    />
                  </label>

                  <label className="form-field">
                    <span>STRATEGY</span>
                    <select
                      value={form.strategy}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          strategy: event.target.value as PortfolioStrategy,
                        }))
                      }
                    >
                      {PORTFOLIO_STRATEGIES.map((strategy) => (
                        <option key={strategy} value={strategy}>
                          {strategy.replaceAll("_", " ")}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="form-field">
                    <span>FORECAST MODEL</span>
                    <select
                      value={form.model}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          model: event.target.value as ForecastModel,
                        }))
                      }
                    >
                      {FORECAST_MODELS.map((model) => (
                        <option key={model} value={model}>
                          {model}
                        </option>
                      ))}
                    </select>
                  </label>

                  <div className="form-field">
                    <span>ASSET UNIVERSE</span>

                    <div className="asset-input-row">
                      <input
                        value={assetInput}
                        onChange={(event) => setAssetInput(event.target.value)}
                        onKeyDown={handleAssetKeyDown}
                        placeholder="e.g. NIFTY50"
                      />

                      <button
                        className="secondary-button"
                        type="button"
                        onClick={addAsset}
                      >
                        Add
                      </button>
                    </div>

                    <div className="asset-chip-list">
                      {form.assets.map((asset) => (
                        <span className="asset-chip" key={asset}>
                          {asset}

                          <button
                            type="button"
                            onClick={() => removeAsset(asset)}
                            aria-label={`Remove ${asset}`}
                          >
                            <X size={12} />
                          </button>
                        </span>
                      ))}
                    </div>
                  </div>

                  <label className="form-field">
                    <span>START TIMESTAMP</span>
                    <input
                      type="datetime-local"
                      value={form.start_timestamp}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          start_timestamp: event.target.value,
                        }))
                      }
                    />
                  </label>

                  <label className="form-field">
                    <span>END TIMESTAMP</span>
                    <input
                      type="datetime-local"
                      value={form.end_timestamp}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          end_timestamp: event.target.value,
                        }))
                      }
                    />
                  </label>
                </div>
                <p className="portfolio-timezone-note">
                  Times are entered in {localTimeZoneLabel()} and converted to UTC for market-data matching.
                  Saved position timestamps are displayed in this local timezone.
                </p>

                <div className="configuration-divider">
                  <div className="section-kicker">
                    RISK TARGET & CONSTRAINTS
                  </div>
                </div>

                <div className="form-grid form-grid-four">
                  <label className="form-field">
                    <span>ANNUALIZED VOLATILITY TARGET</span>
                    <input
                      type="number"
                      min="0.01"
                      step="0.01"
                      value={form.volatility_target}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          volatility_target: Number(event.target.value),
                        }))
                      }
                    />
                    <small>Enter an annualized decimal target (0.10 = 10%). The backend converts it to the dataset's observation frequency.</small>
                  </label>

                  <label className="form-field">
                    <span>MAX POSITION</span>
                    <input
                      type="number"
                      min="0.01"
                      step="0.01"
                      value={form.max_position}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          max_position: Number(event.target.value),
                        }))
                      }
                    />
                  </label>

                  <label className="form-field">
                    <span>MAX TURNOVER</span>
                    <input
                      type="number"
                      min="0.01"
                      step="0.01"
                      value={form.max_turnover}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          max_turnover: Number(event.target.value),
                        }))
                      }
                    />
                  </label>

                  <label className="form-field">
                    <span>TRANSACTION COST</span>
                    <input
                      type="number"
                      min="0"
                      step="0.0001"
                      value={form.transaction_cost}
                      onChange={(event) =>
                        setForm((current) => ({
                          ...current,
                          transaction_cost: Number(event.target.value),
                        }))
                      }
                    />
                  </label>
                </div>

                {error && (
                  <div className="form-error">
                    <ShieldCheck size={16} />
                    <span>{error}</span>
                  </div>
                )}
              </div>

              <div className="modal-footer">
                <button
                  className="secondary-button"
                  type="button"
                  onClick={closeModal}
                  disabled={loading}
                >
                  Cancel
                </button>

                <button className="secondary-button" type="button" onClick={handleCompareStrategies} disabled={loading || comparing}>
                  <BarChart3 size={15} />{comparing ? "Comparing…" : "Compare strategies"}
                </button>
                <button
                  className="primary-button"
                  type="submit"
                  disabled={loading}
                >
                  <Play size={15} />
                  {loading ? "Registering..." : "Create portfolio analysis"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

function ContextRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="context-row">
      <span>{label}</span>
      <strong>{value || "—"}</strong>
    </div>
  );
}
