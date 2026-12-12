import axios from "axios";
import {
  CheckCircle2,
  Database,
  FileCheck2,
  Plus,
  RefreshCw,
  Search,
  AlertCircle,
  Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  getDatasets,
  getDatasetQualityReport,
  validateDataset,
  uploadDataset,
  deleteDataset,
} from "../api/datasets";
import type {
  DatasetListItem,
} from "../types/api";
import "../dataset-upload-responsive.css";
import "../dataset-quality.css";

type ValidationState = {
  valid: boolean;
  errors: string[];
  warnings: string[];
};



export default function Datasets() {
  const [datasets, setDatasets] = useState<DatasetListItem[]>([]);
  const [validation, setValidation] = useState<Record<string, ValidationState>>({});
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [validating, setValidating] = useState<string | null>(null);
  const [uploadName, setUploadName] = useState("");
  const [uploadFrequency, setUploadFrequency] = useState("intraday");
  const [uploadSourceFormat, setUploadSourceFormat] = useState("canonical");
  const [uploadSymbol, setUploadSymbol] = useState("");
  const [uploadToken, setUploadToken] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [uploadMessage, setUploadMessage] = useState("");
  const [qualityReport, setQualityReport] = useState<any>(null);
  const [qualityLoading, setQualityLoading] = useState<string | null>(null);
  const [deletingDataset, setDeletingDataset] = useState<string | null>(null);

  async function loadDatasets(showRefresh = false) {
    try {
      if (showRefresh) {
        setRefreshing(true);
        setError("");
      }
      const response = await getDatasets();
      setDatasets(response.datasets);
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load datasets from the backend.");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => { void loadDatasets(); }, []);

  const filteredDatasets = useMemo(() => {
    const query = search.trim().toLowerCase();
    if (!query) return datasets;
    return datasets.filter((dataset) =>
      dataset.name.toLowerCase().includes(query) ||
      dataset.source.toLowerCase().includes(query) ||
      dataset.frequency.toLowerCase().includes(query) ||
      dataset.fingerprint.toLowerCase().includes(query),
    );
  }, [datasets, search]);

  const registeredAssets = datasets.reduce((total, dataset) => total + dataset.asset_count, 0);
  const validatedCount = datasets.filter((dataset) => validation[datasetKey(dataset)]?.valid).length;

  async function handleQualityReport(dataset: DatasetListItem) {
    try { setQualityLoading(dataset.name); setError(""); const response = await getDatasetQualityReport(dataset.name); setQualityReport(response); }
    catch (err) { setError(err instanceof Error ? err.message : `Unable to assess ${dataset.name}.`); }
    finally { setQualityLoading(null); }
  }

  async function handleUpload(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!uploadFile) {
      setUploadError("Choose a CSV or Parquet file first.");
      return;
    }
    try {
      setUploading(true);
      setUploadError("");
      setUploadMessage("");
      const response = await uploadDataset(uploadFile, uploadName.trim(), uploadFrequency, uploadToken, uploadSourceFormat, uploadSymbol);
      const listItem: DatasetListItem = {
        name: response.name,
        source: response.source,
        frequency: response.frequency,
        asset_count: response.assets.length,
        assets: response.assets,
        row_count: response.row_count,
        start_timestamp: response.start_timestamp,
        end_timestamp: response.end_timestamp,
        fingerprint: response.fingerprint,
      };
      setDatasets((current) => [...current.filter((item) => item.name !== listItem.name), listItem]);
      setUploadMessage(`Uploaded ${response.row_count.toLocaleString()} rows across ${response.assets.length} assets.`);
      setUploadName("");
      setUploadSymbol("");
      setUploadFile(null);
      const input = document.getElementById("dataset-upload-file") as HTMLInputElement | null;
      if (input) input.value = "";
    } catch (err) {
      setUploadError(getUploadErrorMessage(err));
    } finally {
      setUploading(false);
    }
  }

  async function handleDeleteDataset(dataset: DatasetListItem) {
    const confirmed = window.confirm(
      `Delete dataset "${dataset.name}" and its stored market-data file? This cannot be undone. Any linked experiments must be deleted first.`,
    );
    if (!confirmed) return;
    try {
      setDeletingDataset(dataset.name);
      setError("");
      await deleteDataset(dataset.name);
      setDatasets((current) => current.filter((item) => item.name !== dataset.name));
      setValidation((current) => {
        const next = { ...current };
        delete next[datasetKey(dataset)];
        return next;
      });
      if (qualityReport?.dataset_name === dataset.name) setQualityReport(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Unable to delete ${dataset.name}.`);
    } finally {
      setDeletingDataset(null);
    }
  }

  async function handleValidate(dataset: DatasetListItem) {
    const key = datasetKey(dataset);
    try {
      setValidating(key);
      setError("");
      const response = await validateDataset({
        name: dataset.name,
        source: dataset.source,
        frequency: dataset.frequency,
        assets: dataset.assets,
      });
      setValidation((current) => ({
        ...current,
        [key]: { valid: response.valid, errors: response.errors, warnings: response.warnings },
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : `Unable to validate ${dataset.name}.`);
    } finally {
      setValidating(null);
    }
  }

  return (
    <section className="page datasets-page">
      <header className="module-header">
        <div>
          <div className="page-eyebrow">Research data layer</div>
          <h1>Datasets</h1>
          <p className="page-description">Upload a real market-data file to create a usable dataset. Metadata-only registration is not exposed in this workspace.</p>
        </div>
        <div className="module-header-actions">
          <button className="secondary-button" type="button" onClick={() => void loadDatasets(true)} disabled={loading || refreshing}>
            <RefreshCw size={15} className={refreshing ? "spin-icon" : ""} /> Refresh
          </button>
        </div>
      </header>

      <section className="dataset-upload-panel surface">
        <div className="dataset-upload-heading">
          <div><div className="page-eyebrow">Direct ingestion</div><h2>Upload market data</h2><p>Upload canonical OHLCV CSV/Parquet data or raw Binance Vision spot-kline CSV. Intraday bars are recommended for realized-volatility research; daily-only data needs matching intraday history.</p></div>
          <span className="frequency-badge">25 MB maximum</span>
        </div>
        <form className="dataset-upload-form" onSubmit={(event) => void handleUpload(event)}>
          <label className="form-field"><span>Dataset name</span><input value={uploadName} onChange={(event) => setUploadName(event.target.value)} placeholder="e.g. NIFTY50 daily" maxLength={120} required /></label>
          <label className="form-field"><span>Input format</span><select value={uploadSourceFormat} onChange={(event) => setUploadSourceFormat(event.target.value)}><option value="canonical">Canonical OHLCV CSV/Parquet</option><option value="multi_asset_parquet">Multi-asset OHLCV Parquet (generated dataset)</option><option value="binance_vision_spot_klines">Binance Vision spot klines (raw CSV)</option></select></label>
          {uploadSourceFormat === "binance_vision_spot_klines" && <label className="form-field"><span>Binance symbol</span><input value={uploadSymbol} onChange={(event) => setUploadSymbol(event.target.value.toUpperCase())} placeholder="BTCUSDT" required /></label>}
          <label className="form-field"><span>Frequency</span><select value={uploadFrequency} onChange={(event) => setUploadFrequency(event.target.value)}><option value="intraday">Intraday (recommended)</option><option value="daily">Daily (requires intraday history)</option><option value="5min">5-minute</option><option value="1h">Hourly (1h)</option></select></label>
          <label className="form-field"><span>Upload access token</span><input type="password" value={uploadToken} onChange={(event) => setUploadToken(event.target.value)} placeholder="Paste Render upload token" autoComplete="off" required /></label>
          <label className="form-field dataset-file-field"><span>Market data file</span><input id="dataset-upload-file" type="file" accept=".csv,.parquet,.pq" onChange={(event) => setUploadFile(event.target.files?.[0] ?? null)} required /></label>
          <button className="primary-button" type="submit" disabled={uploading || !uploadFile || !uploadName.trim() || !uploadToken.trim()} aria-disabled={uploading || !uploadFile || !uploadName.trim() || !uploadToken.trim()}>{uploading ? <><RefreshCw size={15} className="spin-icon" /> Uploading</> : <><Plus size={15} /> Upload dataset</>}</button>
          {(!uploadFile || !uploadName.trim() || !uploadToken.trim()) && <p className="dataset-upload-requirement">To enable upload, provide a dataset name, your Render upload access token, and a market-data file.</p>}
        </form>
        {uploadError && <div className="inline-error"><AlertCircle size={16} /><span>{uploadError}</span></div>}
        {uploadMessage && <div className="inline-success"><CheckCircle2 size={16} /><span>{uploadMessage}</span></div>}
        <p className="dataset-upload-note">Canonical CSV/Parquet and multi-asset Parquet files must use timestamp, asset_id, open, high, low, close and volume. Choose “Multi-asset OHLCV Parquet” for the generated synchronized five-asset hourly universe. Binance Vision files use the documented 12-column headerless layout; timestamp units are detected from epoch magnitude. The original Binance bytes are retained separately from the derived canonical file. The access token is not saved in the browser. Dataset metadata is stored in Supabase Postgres and uploaded files are stored in the private Supabase Storage bucket. The backend's local DuckDB and file copies are rebuildable caches.</p>
      </section>

      <section className="dataset-stat-grid">
        <StatCard label="Registered datasets" value={datasets.length} icon={<Database size={17} />} />
        <StatCard label="Metadata checks passed" value={validatedCount} icon={<CheckCircle2 size={17} />} tone={validatedCount > 0 ? "success" : "default"} />
        <StatCard label="Registered assets" value={registeredAssets} icon={<Database size={17} />} />
        <StatCard label="Backend state" value={error ? "Error" : loading ? "Loading" : "Connected"} icon={error ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />} tone={error ? "danger" : "success"} />
      </section>

      {error && <div className="inline-error"><AlertCircle size={16} /><span>{error}</span></div>}

      <section className="dataset-workspace surface">
        <div className="dataset-toolbar">
          <div className="dataset-toolbar-title"><Database size={16} /><div><strong>Research datasets</strong><span>{datasets.length} registered {datasets.length === 1 ? "dataset" : "datasets"}</span></div></div>
          <label className="dataset-search"><Search size={15} /><input type="search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search datasets, sources or fingerprints..." /></label>
        </div>

        {loading ? <DatasetLoading /> : error ? (
          <div className="dataset-load-error" role="alert">
            <strong>Dataset records could not be loaded.</strong>
            <span>The backend did not return the saved dataset list. This does not mean the records were deleted.</span>
            <button className="secondary-button" type="button" onClick={() => void loadDatasets(true)} disabled={refreshing}>Retry loading datasets</button>
          </div>
        ) : filteredDatasets.length === 0 ? (
          <DatasetEmpty hasSearch={Boolean(search.trim())} />
        ) : (
          <div className="dataset-table-wrapper">
            <table className="dataset-table">
              <thead><tr><th>Dataset</th><th>Source</th><th>Frequency</th><th>Assets</th><th>Rows</th><th>Period</th><th>Fingerprint</th><th>Metadata check</th><th>Actions</th></tr></thead>
              <tbody>
                {filteredDatasets.map((dataset) => {
                  const key = datasetKey(dataset);
                  const result = validation[key];
                  const isValidating = validating === key;
                  return (
                    <tr key={key}>
                      <td><div className="dataset-name-cell"><span className="dataset-icon"><Database size={15} /></span><div><strong>{dataset.name}</strong><span className="dataset-fingerprint">{dataset.fingerprint || "No fingerprint"}</span></div></div></td>
                      <td>{dataset.source || "—"}</td>
                      <td><span className="frequency-badge">{dataset.frequency || "—"}</span></td>
                      <td><span className="asset-count">{dataset.asset_count} {dataset.asset_count === 1 ? "asset" : "assets"}</span></td>
                      <td className="mono-value">{dataset.row_count.toLocaleString()}</td>
                      <td><div className="date-range"><span>{formatDate(dataset.start_timestamp)}</span><span>→</span><span>{formatDate(dataset.end_timestamp)}</span></div></td>
                      <td><span className="dataset-table-fingerprint">{dataset.fingerprint || "—"}</span></td>
                      <td><StatusBadge result={result} /></td>
                      <td><div className="dataset-row-actions"><button className="table-action" type="button" onClick={() => void handleValidate(dataset)} disabled={isValidating}>{isValidating ? <><RefreshCw size={14} className="spin-icon" /> Checking</> : <><FileCheck2 size={14} /> Check metadata</>}</button><button className="table-action" type="button" onClick={() => void handleQualityReport(dataset)} disabled={qualityLoading === dataset.name}>{qualityLoading === dataset.name ? "Assessing…" : "Quality report"}</button><button className="table-action" type="button" onClick={() => void handleDeleteDataset(dataset)} disabled={deletingDataset === dataset.name} title="Delete dataset"><Trash2 size={14} />{deletingDataset === dataset.name ? "Deleting…" : "Delete"}</button></div></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {qualityReport && <section className="surface dataset-quality-panel"><div className="dataset-toolbar"><div><strong>Data quality — {qualityReport.dataset_name}</strong><p>Assessment of stored OHLCV rows. No rows were changed.</p></div><button className="secondary-button" type="button" onClick={() => setQualityReport(null)}>Close</button></div><div className="dataset-quality-summary"><div><span>Row validity</span><strong>{Number(qualityReport.validity_percentage).toFixed(2)}%</strong><small>{qualityReport.valid_rows} / {qualityReport.row_count} rows</small></div><div><span>Invalid rows</span><strong>{qualityReport.invalid_rows}</strong></div><div><span>Duplicate rows</span><strong>{qualityReport.duplicate_rows}</strong></div><div><span>Assessment</span><strong>{String(qualityReport.status).toUpperCase()}</strong></div></div><h3>Missing values by column</h3>{Object.entries(qualityReport.missing_values_by_column || {}).map(([key,value]) => <p key={key}>{key}: {String(value)}</p>)}<h3>Time gaps</h3><p>{qualityReport.time_coverage?.note}</p>{(qualityReport.time_coverage?.per_asset || []).map((item:any) => <p key={item.asset_id}>{item.asset_id}: {item.estimated_missing_intervals} estimated missing intervals</p>)}<h3>Suspicious price movements</h3><p>{qualityReport.suspicious_price_movements?.note}</p>{(qualityReport.suspicious_price_movements?.per_asset || []).map((item:any) => <p key={item.asset_id}>{item.asset_id}: {item.flagged_returns} flagged returns from {item.observations} observations</p>)}<ul>{(qualityReport.limitations || []).map((item:string) => <li key={item}>{item}</li>)}</ul></section>}
    </section>
  );
}

function datasetKey(dataset: DatasetListItem) { return `${dataset.name}-${dataset.fingerprint}`; }

function StatusBadge({ result }: { result?: ValidationState }) {
  if (!result) return <span className="status-badge status-neutral"><span />Not checked</span>;
  return result.valid ? <span className="status-badge status-success"><span />Metadata valid</span> : <span className="status-badge status-danger"><span />Metadata mismatch</span>;
}

function StatCard({ label, value, icon, tone = "default" }: { label: string; value: string | number; icon: React.ReactNode; tone?: "default" | "success" | "danger" }) {
  return <div className={`dataset-stat-card stat-${tone}`}><div className="dataset-stat-icon">{icon}</div><div><span>{label}</span><strong>{value}</strong></div></div>;
}

function DatasetLoading() { return <div className="dataset-loading">{[1,2,3,4].map((item) => <div className="dataset-skeleton-row" key={item}><span /><span /><span /><span /><span /></div>)}</div>; }

function DatasetEmpty({ hasSearch }: { hasSearch: boolean }) {
  return <div className="dataset-empty"><div className="dataset-empty-icon"><Database size={23} /></div><h2>{hasSearch ? "No matching datasets" : "No datasets uploaded"}</h2><p>{hasSearch ? "Try a different dataset, source or fingerprint search." : "Upload a canonical OHLCV file or a raw Binance Vision spot-kline CSV using the ingestion panel above. Metadata-only registration is intentionally not offered in the research workspace."}</p></div>;
}

function formatDate(value: string | null) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("en-IN", { year: "numeric", month: "short", day: "2-digit" }).format(date);
}


function getUploadErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (detail && typeof detail === "object") {
      const payload = detail as { message?: unknown; missing_columns?: unknown };
      const message = typeof payload.message === "string" ? payload.message : "";
      const missing = Array.isArray(payload.missing_columns)
        ? payload.missing_columns.filter((column): column is string => typeof column === "string")
        : [];
      if (message && missing.length) return `${message} Missing: ${missing.join(", ")}.`;
      if (message) return message;
      return JSON.stringify(detail);
    }
    if (error.response?.status) {
      return `Upload failed (HTTP ${error.response.status}). The backend did not return a validation message.`;
    }
  }
  return error instanceof Error ? error.message : "Dataset upload failed.";
}
