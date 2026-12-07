import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer,
  Tooltip, XAxis, YAxis, BarChart, Bar,
} from "recharts";
import { getExperimentPredictions } from "../api/experiments";

type MetricValue = { value: number; confidence_interval?: { lower: number; upper: number } | null };
type Prediction = { timestamp: string; asset_id: string; model: string; prediction: number; actual_volatility: number };
type Props = { experimentName: string; result: Record<string, unknown> };

const number = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : null;
const fmt = (value: number, digits = 5) => value.toFixed(digits);
const pct = (value: number) => `${value.toFixed(1)}%`;

type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue };

function readableLabel(value: string) {
  return value.replace(/_/g, " ").replace(/([a-z])([A-Z])/g, "$1 $2").replace(/\\b\\w/g, (letter) => letter.toUpperCase());
}

function formatJsonScalar(value: string | number | boolean | null) {
  if (value === null) return "—";
  if (typeof value === "number") return Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 8 }) : "—";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return value;
}

function JsonValueView({ value, depth = 0 }: { value: JsonValue; depth?: number }) {
  if (value === null || typeof value !== "object") {
    return <span className="experiment-json-value">{String(formatJsonScalar(value))}</span>;
  }
  if (Array.isArray(value)) {
    if (!value.length) return <span className="experiment-json-value">No records</span>;
    if (value.every((item) => item === null || ["string", "number", "boolean"].includes(typeof item))) {
      return <div className="experiment-json-chips">{value.slice(0, 30).map((item, index) => <span key={index}>{String(formatJsonScalar(item as string | number | boolean | null))}</span>)}{value.length > 30 && <small>+{value.length - 30} more</small>}</div>;
    }
    return <div className="experiment-json-records">{value.slice(0, 20).map((item, index) => <article className="experiment-json-record" key={index}><strong>Record {index + 1}</strong><JsonValueView value={item as JsonValue} depth={depth + 1} /></article>)}{value.length > 20 && <p className="experiment-section-help">Showing 20 of {value.length} records. Full data remains available in the JSON view.</p>}</div>;
  }
  const entries = Object.entries(value);
  if (!entries.length) return <span className="experiment-json-value">No data</span>;
  return <div className={depth === 0 ? "experiment-json-grid" : "experiment-json-nested"}>{entries.map(([key, item]) => <section className="experiment-json-field" key={key}><h4>{readableLabel(key)}</h4><JsonValueView value={item as JsonValue} depth={depth + 1} /></section>)}</div>;
}

export function ResearchDataView({ title, data }: { title: string; data: Record<string, unknown> }) {
  if (!Object.keys(data).length) return null;
  return <section className="experiment-results-section experiment-research-data"><h3>{title}</h3><JsonValueView value={data as JsonValue} /></section>;
}

export default function ExperimentResults({ experimentName, result }: Props) {
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const evaluation = (result.evaluation ?? {}) as { assets?: Record<string, { model_metrics?: Record<string, Record<string, MetricValue>>; pairwise_diebold_mariano?: Record<string, Record<string, { p_value?: number; mean_loss_difference?: number; statistic?: number }>>; model_confidence_set?: { included_models?: string[]; eliminated_models?: string[]; confidence_level?: number; p_value?: number } }> };
  const assetEntries = Object.entries(evaluation.assets ?? {});
  const [assetId, setAssetId] = useState("");
  const selectedAsset = assetId || assetEntries[0]?.[0] || "";
  const assetEvaluation = evaluation.assets?.[selectedAsset];
  const metrics = assetEvaluation?.model_metrics ?? {};

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    getExperimentPredictions(experimentName)
      .then((rows) => { if (active) setPredictions(rows); })
      .catch((err: unknown) => { if (active) setError(err instanceof Error ? err.message : "Unable to load saved prediction records."); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [experimentName]);

  const chartData = useMemo(() => {
    const rows = predictions.filter((row) => row.asset_id === selectedAsset);
    const byTime = new Map<string, Record<string, string | number>>();
    rows.forEach((row) => {
      const time = row.timestamp;
      const point = byTime.get(time) ?? { timestamp: time, actual: row.actual_volatility };
      point[row.model] = row.prediction;
      byTime.set(time, point);
    });
    return [...byTime.values()].sort((a, b) => String(a.timestamp).localeCompare(String(b.timestamp)));
  }, [predictions, selectedAsset]);

  const modelNames = Object.keys(metrics);
  const metricNames = ["MAE", "RMSE", "QLIKE"].filter((metric) => modelNames.some((model) => number(metrics[model]?.[metric]?.value) !== null));
  const comparisons = metricNames.map((metric) => {
    const values = modelNames.map((model) => ({ model, value: number(metrics[model]?.[metric]?.value) })).filter((item): item is { model: string; value: number } => item.value !== null);
    values.sort((a, b) => a.value - b.value);
    return { metric, values, best: values[0] };
  });
  const primary = comparisons.find((item) => item.metric === "QLIKE") ?? comparisons[0];
  const metricNarratives = comparisons.map(({ metric, values }) => {
    if (values.length < 2) return `${metric}: only one model value is available.`;
    const [winner, runnerUp] = values;
    const relative = runnerUp.value === 0 ? null : ((runnerUp.value - winner.value) / runnerUp.value) * 100;
    return `${winner.model} ${relative === null ? "has a different" : `${relative.toFixed(1)}% lower`} ${metric} loss (${fmt(winner.value)} vs ${fmt(runnerUp.value)}) than ${runnerUp.model}.`;
  });
  const other = primary?.values[1];
  const best = primary?.best;
  const improvement = best && other && other.value !== 0 ? ((other.value - best.value) / other.value) * 100 : null;
  const dm = best && other ? assetEvaluation?.pairwise_diebold_mariano?.[best.model]?.[other.model] : undefined;
  const pValue = number(dm?.p_value);
  const mcs = assetEvaluation?.model_confidence_set;

  const errorData = chartData.map((point) => {
    const actual = number(point.actual) ?? 0;
    const next: Record<string, string | number> = { timestamp: point.timestamp };
    modelNames.forEach((model) => {
      const forecast = number(point[model]);
      if (forecast !== null) next[model] = actual - forecast;
    });
    return next;
  });

  return (
    <div className="experiment-analytics">
      <div className="experiment-interpretation">
        <div className="page-eyebrow">RESEARCH INTERPRETATION</div>
        <h3>What the results mean</h3>
        {primary && best ? (
          <>
            {other ? (
              <p><strong>{best.model}</strong> recorded the lowest {primary.metric} ({fmt(best.value)}) compared with {other.model} ({fmt(other.value)}), a {improvement === null ? "—" : pct(improvement)} lower loss on this out-of-sample sample. {primary.metric} is a loss metric, so lower is better.</p>
            ) : (
              <p>Evaluation metrics are available for <strong>{best.model}</strong>. This experiment evaluated one model, so a cross-model ranking or relative improvement cannot be calculated. {primary.metric} is a loss metric; lower values indicate lower forecast loss, but this result alone does not establish superiority over another model.</p>
            )}
            <ul className="experiment-interpretation-metrics">{metricNarratives.map((line) => <li key={line}>{line}</li>)}</ul>
            {other && pValue !== null ? (
              <p>The paired Diebold–Mariano test for QLIKE reports p = {pValue.toFixed(4)}. {pValue < 0.05 ? "This comparison is statistically significant at the 5% level." : "This does not establish a statistically significant difference at the 5% level; treat the apparent ranking as descriptive rather than proof of superiority."}</p>
            ) : <p>A paired significance test is not available because at least two models with common out-of-sample observations are required.</p>}
            {other && mcs?.included_models?.length ? <p>The {((mcs.confidence_level ?? 0.9) * 100).toFixed(0)}% model-confidence-set procedure retained: {mcs.included_models.join(", ")}. Inclusion means the test did not eliminate these models; it does not prove they are equivalent.</p> : null}
          </>
        ) : <p>Evaluation metrics are not present in the saved evaluation data for this experiment. No model ranking is inferred.</p>}
        <p className="experiment-interpretation-caveat">Interpretation is limited to this dataset, asset, forecast horizon and walk-forward evaluation window. It is not evidence of future trading profitability.</p>
      </div>

      <div className="experiment-results-section">
        <div className="experiment-results-title-row">
          <h3>Out-of-sample forecast vs realized volatility</h3>
          {assetEntries.length > 1 && <label className="experiment-asset-select">Asset <select value={selectedAsset} onChange={(event) => setAssetId(event.target.value)}>{assetEntries.map(([asset]) => <option key={asset} value={asset}>{asset}</option>)}</select></label>}
        </div>
        {loading ? <p className="experiment-chart-message">Loading persisted prediction observations…</p> : error ? <p className="experiment-chart-message error">{error}</p> : chartData.length ? (
          <div className="experiment-chart-container">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 10, right: 18, left: 8, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} minTickGap={28} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="actual" name="Realized volatility" stroke="#111827" strokeWidth={2} dot={false} connectNulls={false} />
                {modelNames.map((model, index) => <Line key={model} type="monotone" dataKey={model} stroke={["#2563eb", "#d97706", "#059669", "#9333ea"][index % 4]} strokeWidth={1.7} dot={false} connectNulls={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : <p className="experiment-chart-message">No persisted prediction rows are available for this asset. Charts are intentionally not fabricated.</p>}
      </div>

      <div className="experiment-results-section">
        <h3>Forecast error through time</h3>
        <p className="experiment-section-help">Realized volatility minus forecast volatility. Values above zero indicate under-forecasting; below zero indicate over-forecasting.</p>
        {errorData.length ? <div className="experiment-chart-container"><ResponsiveContainer width="100%" height="100%"><LineChart data={errorData}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="timestamp" tick={{ fontSize: 10 }} minTickGap={28} /><YAxis tick={{ fontSize: 10 }} /><Tooltip /><Legend />{modelNames.map((model, index) => <Line key={model} type="monotone" dataKey={model} stroke={["#2563eb", "#d97706", "#059669", "#9333ea"][index % 4]} dot={false} />)}</LineChart></ResponsiveContainer></div> : <p className="experiment-chart-message">Prediction observations are required to calculate forecast errors.</p>}
      </div>

      <div className="experiment-results-section">
        <h3>Model performance comparison</h3>
        <div className="experiment-metric-grid">
          {comparisons.map(({ metric, values }) => (
            <article className="experiment-metric-card" key={metric}>
              <strong>{metric}</strong>
              <div className="experiment-metric-chart"><ResponsiveContainer width="100%" height="100%"><BarChart data={values} layout="vertical" margin={{ top: 3, right: 12, left: 8, bottom: 3 }}><XAxis type="number" tick={{ fontSize: 9 }} /><YAxis type="category" dataKey="model" width={82} tick={{ fontSize: 9 }} /><Tooltip formatter={(value) => typeof value === "number" ? fmt(value, 6) : value} /><Bar dataKey="value" fill="#2563eb" radius={[0, 4, 4, 0]} /></BarChart></ResponsiveContainer></div>
              {values.map((item) => { const ci = metrics[item.model]?.[metric]?.confidence_interval; return <div className="experiment-ci-row" key={item.model}><span>{item.model}</span><span>{fmt(item.value, 6)}{ci ? ` · CI [${fmt(ci.lower, 6)}, ${fmt(ci.upper, 6)}]` : ""}</span></div>; })}
            </article>
          ))}
        </div>
      </div>

      {assetEvaluation?.pairwise_diebold_mariano && (
        <div className="experiment-results-section">
          <h3>Pairwise Diebold–Mariano tests</h3>
          <p className="experiment-section-help">QLIKE loss comparisons across common out-of-sample observations. A p-value below 0.05 indicates evidence of a difference at the 5% level.</p>
          <div className="table-wrap"><table className="data-table"><thead><tr><th>Model A</th><th>Model B</th><th>Mean loss difference</th><th>DM statistic</th><th>p-value</th><th>5% result</th></tr></thead><tbody>
            {Object.entries(assetEvaluation.pairwise_diebold_mariano).flatMap(([modelA, pairs]) => Object.entries(pairs).filter(([modelB]) => modelA.localeCompare(modelB) < 0).map(([modelB, test]) => <tr key={modelA + modelB}><td>{modelA}</td><td>{modelB}</td><td>{typeof test.mean_loss_difference === "number" ? test.mean_loss_difference.toFixed(6) : "—"}</td><td>{typeof test.statistic === "number" ? test.statistic.toFixed(4) : "—"}</td><td>{typeof test.p_value === "number" ? test.p_value.toFixed(4) : "—"}</td><td>{typeof test.p_value === "number" ? test.p_value < 0.05 ? "Significant" : "Not significant" : "—"}</td></tr>))}
          </tbody></table></div>
        </div>
      )}
      {mcs && (
        <div className="experiment-results-section">
          <h3>Model Confidence Set</h3>
          <div className="experiment-results-stats">
            <div><span>Confidence level</span><strong>{((mcs.confidence_level ?? 0.9) * 100).toFixed(0)}%</strong></div>
            <div><span>Bootstrap p-value</span><strong>{typeof mcs.p_value === "number" ? mcs.p_value.toFixed(4) : "—"}</strong></div>
            <div><span>Included models</span><strong>{mcs.included_models?.length ?? 0}</strong></div>
            <div><span>Eliminated models</span><strong>{(mcs.eliminated_models?.length ?? 0)}</strong></div>
          </div>
          <p className="experiment-section-help">Retained: {(mcs.included_models ?? []).join(", ") || "Not reported"}. Retention means the procedure did not eliminate a model; it does not prove the models are equivalent.</p>
        </div>
      )}

      <details className="experiment-results-raw"><summary>Full forecast evaluation (JSON)</summary><pre className="experiment-results-json">{JSON.stringify(evaluation, null, 2)}</pre></details>
    </div>
  );
}
