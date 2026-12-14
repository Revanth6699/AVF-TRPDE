import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { isAxiosError } from "axios";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  ClipboardList,
  Download,
  FileBarChart,
  FileCheck2,
  FileText,
  FlaskConical,
  Gauge,
  History,
  Layers3,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Target,
  X,
} from "lucide-react";

import {
  createReport,
  getReport,
  listReports,
  runReport,
  type ReportRequest,
  type ReportResponse,
  type ReportRunResponse,
} from "../api/reports";

type ReportRecord = {
  response: ReportResponse;
  request: ReportRequest;
};

const REPORT_TYPE_SUGGESTIONS = [
  { label: "Full Research Report", value: "full_research_report" },
  { label: "Volatility & Forecasting", value: "volatility_forecasting" },
  { label: "Tail-Risk Analysis", value: "tail_risk_analysis" },
  { label: "Portfolio Decision Report", value: "portfolio_decision_report" },
  { label: "Stress & Robustness Report", value: "stress_robustness_report" },
];

const EMPTY_FORM: ReportRequest = {
  experiment_name: "",
  dataset_name: "",
  report_type: "full_research_report",
  start_timestamp: "",
  end_timestamp: "",
  include_forecasts: true,
  include_risk: true,
  include_portfolio: true,
  include_stress: true,
  include_statistical_tests: true,
};

function getApiErrorMessage(
  error: unknown,
  fallback: string,
): string {
  if (isAxiosError(error)) {
    const detail = error.response?.data?.detail;

    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }

    if (error.message) {
      return error.message;
    }
  }

  if (error instanceof Error && error.message) {
    return error.message;
  }

  return fallback;
}

function formatDateTime(value: string): string {
  if (!value) {
    return "—";
  }

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString([], {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function formatMetric(value: number): string {
  if (!Number.isFinite(value)) {
    return "—";
  }

  return value.toFixed(4);
}

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character] ?? character);
}

type ParsedReportSection = {
  kind: "table" | "stats" | "text";
  headers?: string[];
  rows?: string[][];
  notes?: string[];
  text?: string;
  stats?: Record<string, StatisticalAsset>;
};

function parseReportSection(title: string, content: string): ParsedReportSection {
  const lines = content.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const notes = lines.filter((line) => /^(Sampling note:|Drawdown path|Attribution |Performance values|This report |The report )/i.test(line));

  if (title === "Out-of-sample forecast evidence") {
    const rows = [...content.matchAll(/-\s*([^:]+):\s*(\d+)\s+observations across\s+(\d+)\s+assets\s+[\r\n]+(?:Sampling note:[^\r\n]*[\r\n]+)?MAE=([^,]+),\s*RMSE=([^,]+),\s*QLIKE=([^\s]+)/g)]
      .map((m) => [m[1].trim(), m[2], m[3], formatValue(Number(m[4]), 6), formatValue(Number(m[5]), 6), formatValue(Number(m[6]), 6)]);
    if (rows.length) return { kind: "table", headers: ["Forecast model", "Observations", "Assets", "MAE ↓", "RMSE ↓", "QLIKE"], rows, notes };
  }
  if (title === "Tail-risk estimates") {
    const rows = [...content.matchAll(/-\s*([^:]+):\s*(\d+)\s+risk observations across\s+(\d+)\s+assets;\s*mean VaR95=([^;]+);\s*mean VaR99=([^;]+);\s*mean ES95=([^\s]+)/g)]
      .map((m) => [m[1].trim(), m[2], m[3], formatValue(Number(m[4]), 6), formatValue(Number(m[5]), 6), formatValue(Number(m[6]), 6)]);
    if (rows.length) return { kind: "table", headers: ["Risk model", "Observations", "Assets", "Mean VaR 95%", "Mean VaR 99%", "Mean ES 95%"], rows, notes };
  }
  if (title === "Portfolio results") {
    const rows = [...content.matchAll(/-\s*([^\s]+)\s+\(([^,]+),\s*run_id=[^)]+\):\s*(\d+)\s+selected observations;\s*full-run sampled-observation compound return=([^;]+);\s*full-run sampled-observation max drawdown=([^;]+);\s*report-window sampled-observation compound return=([^;]+);\s*report-window sampled-observation max drawdown=([^;]+);\s*median saved-observation gap=([^\s]+)/g)]
      .map((m) => [m[2].trim(), m[1].replaceAll("_", " "), m[3], formatValue(Number(m[4]), 4), formatValue(Number(m[5]), 4), formatValue(Number(m[6]), 4), formatValue(Number(m[7]), 4), m[8]]);
    if (rows.length) return { kind: "table", headers: ["Forecast model", "Strategy", "N", "Sampled return", "Sampled max drawdown", "Window return", "Window max drawdown", "Median gap"], rows, notes: lines.filter((line) => line.startsWith("Drawdown path") || line.startsWith("Attribution") || line.startsWith("Performance values")) };
  }
  if (title === "Stress-test results") {
    const headerIndex = lines.findIndex((line) => /Strategy\s+Status\s+Scenarios\s+Valid scenarios/i.test(line));
    if (headerIndex >= 0) {
      const rows = lines.slice(headerIndex + 1).map((line) => line.split(/\t|\s{2,}/).map((part) => part.trim())).filter((parts) => parts.length >= 4).map((parts) => [parts[0], parts[1], parts[2], parts[3]]);
      if (rows.length) return { kind: "table", headers: ["Strategy", "Status", "Scenarios", "Valid scenarios"], rows, notes };
    }
    const rows = [...content.matchAll(/-\s*([^:]+):\s*status=([^;]+);\s*scenarios=(\d+);\s*valid scenarios=(\d+)/g)].map((m) => [m[1].replaceAll("_", " "), m[2], m[3], m[4]]);
    if (rows.length) return { kind: "table", headers: ["Strategy", "Status", "Scenarios", "Valid scenarios"], rows, notes };
  }
  if (title === "VaR backtesting and risk forecast evaluation") {
    const rows: string[][] = [];
    const diagnostics: string[] = [];
    let currentLabel = "";
    const recordPattern = /^-\s*([^/\r\n]+?)\s*\/\s*([A-Z0-9]+)\s*\/\s*(VaR\d+):\s*(\d+)\/(\d+)\s+exceptions\s+\(([^;]+);\s*expected\s+([^)]+)\);\s*(.*)$/;
    for (const line of lines) {
      const match = line.match(recordPattern);
      if (match) {
        const [, model, asset, level, exceptions, observations, observedRate, expectedRate, detail] = match;
        const kupiec = detail.match(/Kupiec LR p=([0-9.eE+-]+)/i)?.[1];
        const exact = detail.match(/exact binomial p=([0-9.eE+-]+)/i)?.[1];
        const independence = detail.match(/Christoffersen independence p=([0-9.eE+-]+)/i)?.[1];
        const conditional = detail.match(/conditional-coverage p=([0-9.eE+-]+)/i)?.[1];
        currentLabel = model.trim() + " / " + asset + " / " + level;
        const currentRow = [
          model.trim(), asset, level, exceptions + "/" + observations,
          observedRate.trim(), expectedRate.trim(),
          kupiec ? formatValue(Number(kupiec), 5) : "N/A",
          independence ? formatValue(Number(independence), 5) : "N/A",
          conditional ? formatValue(Number(conditional), 5) : "N/A",
        ];
        rows.push(currentRow);
        if (exact) diagnostics.push(currentLabel + ": exact binomial p=" + formatValue(Number(exact), 5) + ".");
      } else if (currentLabel) {
        const transitions = line.match(/exception transitions\s+(n01=\d+,\s*n11=\d+)/i)?.[1];
        if (transitions) diagnostics.push(currentLabel + ": " + transitions + ".");
        const coverage = line.match(/coverage p=([0-9.eE+-]+)/i)?.[1];
        if (coverage) diagnostics.push(currentLabel + ": coverage p=" + formatValue(Number(coverage), 5) + ".");
        if (/Finite-sample|ES95 descriptive|ES95 calibration|diagnostics unavailable/i.test(line)) diagnostics.push(line.replace(/^[-\s]+/, ""));
      }
    }
    if (rows.length) return {
      kind: "table",
      headers: ["Model", "Asset", "Level", "Exceptions", "Observed rate", "Expected rate", "Kupiec p", "Independence p", "Conditional p"],
      rows,
      notes: diagnostics,
    };
  }
  if (title === "Forecast evaluation and statistical tests") {
    const parsed = extractJson(content);
    if (parsed && typeof parsed === "object" && "assets" in parsed) return { kind: "stats", stats: (parsed as { assets: Record<string, StatisticalAsset> }).assets };
  }
  return { kind: "text", text: content };
}


function htmlTable(headers: string[], rows: string[][]): string {
  const head = headers.map((header) => "<th>" + escapeHtml(header) + "</th>").join("");
  const body = rows.map((row) => "<tr>" + row.map((cell) => "<td>" + escapeHtml(cell) + "</td>").join("") + "</tr>").join("");
  return "<table><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table>";
}

function htmlText(content: string): string {
  const lines = content.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const output: string[] = [];
  let list: string[] = [];
  const flush = () => { if (list.length) output.push("<ul>" + list.map((item) => "<li>" + escapeHtml(item.replace(/^[-•]\s*/, "")) + "</li>").join("") + "</ul>"); list = []; };
  for (const line of lines) {
    if (/^[-•]\s+/.test(line)) list.push(line);
    else { flush(); output.push("<p>" + escapeHtml(line) + "</p>"); }
  }
  flush();
  return output.join("");
}

function cleanPdfNotes(title: string, notes: string[]): string[] {
  // Keep the PDF focused on the backtesting summary table. Detailed
  // per-model exact-binomial, confidence-interval and ES calibration
  // diagnostics remain available in the on-screen methodology disclosure.
  if (title === "VaR backtesting and risk forecast evaluation") return [];

  const seen = new Set<string>();
  return notes
    .map((note) => note.trim())
    .filter(Boolean)
    .filter((note) => {
      if (seen.has(note)) return false;
      seen.add(note);
      if (title === "Portfolio results" && /^(Drawdown path|Attribution check:|Attribution coverage warning:)/i.test(note)) return false;
      return true;
    });
}

function downloadReportPdf(report: ReportResponse, request: ReportRequest) {
  const printWindow = window.open("", "_blank");
  if (!printWindow) { window.alert("Allow pop-ups for this site to download the report as PDF."); return; }
  const sections = report.sections.map((section, index) => {
    const parsed = parseReportSection(section.title, section.content);
    let body = "";
    if (parsed.kind === "table" && parsed.headers && parsed.rows) {
      body = htmlTable(parsed.headers, parsed.rows);
      const pdfNotes = cleanPdfNotes(section.title, parsed.notes ?? []);
      if (pdfNotes.length) body += '<div class="notes">' + htmlText(pdfNotes.join("\n")) + "</div>";
    } else if (parsed.kind === "stats" && parsed.stats) {
      body = Object.entries(parsed.stats).map(([asset, result]) => {
        const rows = Object.entries(result.model_metrics ?? {}).map(([model, metrics]) => [model, formatValue(metrics.MAE?.value, 6), formatValue(metrics.RMSE?.value, 6), formatValue(metrics.QLIKE?.value, 6), String(result.observation_counts?.[model] ?? "—")]);
        return "<h3>" + escapeHtml(asset) + "</h3>" + htmlTable(["Model", "MAE", "RMSE", "QLIKE", "N"], rows);
      }).join("");
    } else body = htmlText(parsed.text ?? section.content);
    return '<section><div class="kicker">SECTION ' + String(index + 1).padStart(2, "0") + "</div><h2>" + escapeHtml(section.title) + "</h2>" + body + "</section>";
  }).join("");
  const title = escapeHtml(report.report_type.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()));
  const html = '<!doctype html><html><head><meta charset="utf-8"><title>' + title + " — " + escapeHtml(report.experiment_name) + '</title><style>' +
    '@page{size:A4;margin:16mm 15mm}*{box-sizing:border-box}body{font:9pt/1.5 Arial,sans-serif;color:#202a35;margin:0}' +
    'header{border-bottom:3px solid #172b43;padding:0 0 18px;margin-bottom:22px}.eyebrow,.kicker{font-size:7pt;letter-spacing:1.6px;color:#64748b;font-weight:700;text-transform:uppercase}' +
    'h1{font-size:25pt;line-height:1.15;margin:9px 0}.subtitle{font-size:11pt;color:#526173}.meta{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:18px}' +
    '.meta div{background:#f3f6f9;border:1px solid #e2e8f0;padding:9px 11px;border-radius:5px}.meta small{display:block;color:#64748b;text-transform:uppercase;font-size:6.5pt;margin-bottom:3px}' +
    'section{margin:22px 0;break-inside:auto}h2{font-size:14pt;margin:5px 0 12px;padding-bottom:7px;border-bottom:1px solid #dbe2ea}h3{font-size:10pt;margin:16px 0 6px}' +
    'p{margin:7px 0;overflow-wrap:anywhere}ul{margin:6px 0;padding-left:18px}li{margin:3px 0}.notes{margin-top:10px;padding:8px 10px;background:#f7f9fb;border-left:3px solid #94a3b8;font-size:8pt;color:#475569}' +
    'table{width:100%;border-collapse:collapse;font-size:7.5pt;margin:8px 0 14px;page-break-inside:auto}thead{display:table-header-group}tr{break-inside:avoid}th{background:#edf2f7;color:#334155;font-weight:700;text-align:left}td,th{border-bottom:1px solid #dbe2ea;padding:6px 7px;vertical-align:top}' +
    '.metrics{display:flex;flex-wrap:wrap;gap:7px;margin-top:10px}.metrics span{display:flex;gap:8px;background:#f3f6f9;padding:6px 8px;border-radius:4px}.metrics b{color:#64748b;text-transform:capitalize}' +
    'footer{border-top:1px solid #dbe2ea;margin-top:28px;padding-top:10px;color:#64748b;font-size:7.5pt}</style></head><body>' +
    '<header><div class="eyebrow">AVF / TRPDE · QUANTITATIVE RESEARCH</div><h1>' + title + '</h1><div class="subtitle">' + escapeHtml(report.experiment_name) + '</div><div class="meta">' +
    '<div><small>Dataset</small>' + escapeHtml(report.dataset_name) + '</div><div><small>Status</small>' + escapeHtml(report.status) + '</div>' +
    '<div><small>Generated</small>' + escapeHtml(formatDateTime(report.generated_at)) + '</div><div><small>Analysis window</small>' + escapeHtml(formatDateTime(request.start_timestamp)) + ' – ' + escapeHtml(formatDateTime(request.end_timestamp)) + '</div></div></header>' +
    sections + '<footer>Source: persisted AVF-TRPDE research outputs. Sampled-observation statistics are not continuous hourly performance. Historical results are not guarantees of future performance.</footer>' +
    '<script>window.addEventListener("load",()=>setTimeout(()=>window.print(),350));</script></body></html>';
  printWindow.document.open(); printWindow.document.write(html); printWindow.document.close();
}

function getScopeCount(request: ReportRequest): number {
  return [
    request.include_forecasts,
    request.include_risk,
    request.include_portfolio,
    request.include_stress,
    request.include_statistical_tests,
  ].filter(Boolean).length;
}


type StatisticalAsset = {
  model_metrics?: Record<string, Record<string, { value?: number; confidence_interval?: { lower?: number; upper?: number } }>>;
  model_confidence_set?: { included_models?: string[]; eliminated_models?: string[]; p_value?: number; observations?: number };
  pairwise_diebold_mariano?: Record<string, Record<string, { mean_loss_difference?: number; p_value?: number; statistic?: number; observations?: number; loss?: string }>>;
  observation_counts?: Record<string, number>;
};

function extractJson(content: string): unknown | null {
  const start = content.indexOf("{");
  if (start < 0) return null;
  try { return JSON.parse(content.slice(start)); } catch { return null; }
}
const tableStyle: React.CSSProperties = { width: "100%", borderCollapse: "collapse", fontSize: "0.86rem" };
const cellStyle: React.CSSProperties = { padding: "10px 12px", textAlign: "left", borderBottom: "1px solid var(--border, #dedbd5)", verticalAlign: "top" };
const headStyle: React.CSSProperties = { ...cellStyle, fontSize: "0.72rem", letterSpacing: ".06em", textTransform: "uppercase", color: "var(--muted, #777)" };

function DataTable({ headers, rows }: { headers: string[]; rows: Array<Array<React.ReactNode>> }) {
  return <div style={{ width: "100%", overflowX: "auto" }}>
    <table style={tableStyle}>
      <thead><tr>{headers.map((header) => <th key={header} style={headStyle}>{header}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={index}>{row.map((value, cell) => <td key={cell} style={cellStyle}>{value ?? "—"}</td>)}</tr>)}</tbody>
    </table>
  </div>;
}
function formatValue(value: unknown, digits = 4): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

function ReportSectionContent({ title, content }: { title: string; content: string }) {
  const parsed = parseReportSection(title, content);
  if (parsed.kind === "table" && parsed.headers && parsed.rows) {
    return <div className="report-structured-content">
      <DataTable headers={parsed.headers} rows={parsed.rows} />
      {parsed.notes && parsed.notes.length > 0 && <details className="report-method-notes">
        <summary>Methodology, sampling notes & diagnostics</summary>
        <ul>{parsed.notes.map((note, index) => <li key={index}>{note}</li>)}</ul>
      </details>}
    </div>;
  }
  if (parsed.kind === "stats" && parsed.stats) {
    return <div className="report-statistical-assets">
      {Object.entries(parsed.stats).map(([asset, result]) => {
        const metricRows = Object.entries(result.model_metrics ?? {}).map(([model, metrics]) => [model, formatValue(metrics.MAE?.value, 6), formatValue(metrics.RMSE?.value, 6), formatValue(metrics.QLIKE?.value, 6), result.observation_counts?.[model] ?? "—"]);
        const pairwiseRows = Object.entries(result.pairwise_diebold_mariano ?? {}).flatMap(([model, comparisons]) => Object.entries(comparisons).map(([opponent, test]) => [model, opponent, formatValue(test.mean_loss_difference, 6), formatValue(test.statistic, 3), formatValue(test.p_value, 4), test.observations ?? "—"]));
        const confidence = result.model_confidence_set;
        return <section className="report-statistical-asset" key={asset}>
          <div className="report-statistical-asset-heading"><h5>{asset}</h5><span>{Object.keys(result.model_metrics ?? {}).length} models compared</span></div>
          <DataTable headers={["Model", "MAE ↓", "RMSE ↓", "QLIKE", "N"]} rows={metricRows} />
          {confidence && <p className="report-statistical-confidence">Model confidence set: <strong>{(confidence.included_models ?? []).join(", ") || "Not reported"}</strong> · p = {formatValue(confidence.p_value, 4)} · N = {confidence.observations ?? "—"}</p>}
          {pairwiseRows.length > 0 && <details className="report-method-notes"><summary>Pairwise Diebold–Mariano tests ({pairwiseRows.length})</summary><DataTable headers={["Model", "Compared with", "Mean loss difference", "Statistic", "p-value", "N"]} rows={pairwiseRows} /></details>}
        </section>;
      })}
      <details className="report-method-notes"><summary>Raw statistical payload (technical appendix)</summary><pre>{JSON.stringify({ assets: parsed.stats }, null, 2)}</pre></details>
    </div>;
  }
  if (title === "Research configuration") {
    const fields = content.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    return <dl className="report-configuration-list">{fields.map((line, index) => {
      const split = line.indexOf(":");
      return <div key={index}><dt>{split > -1 ? line.slice(0, split) : "Configuration"}</dt><dd>{split > -1 ? line.slice(split + 1).trim() : line}</dd></div>;
    })}</dl>;
  }
  const lines = (parsed.text ?? content).split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  return <div className="report-readable-text">{lines.map((line, index) => /^[-•]\s+/.test(line)
    ? <p className="report-readable-bullet" key={index}>{line.replace(/^[-•]\s+/, "")}</p>
    : <p key={index}>{line}</p>)}</div>;
}

export default function Reports() {
  const [records, setRecords] = useState<ReportRecord[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);

  const [form, setForm] = useState<ReportRequest>(EMPTY_FORM);
  const [search, setSearch] = useState("");

  const [isModalOpen, setIsModalOpen] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [isRunning, setIsRunning] = useState(false);

  const [error, setError] = useState("");
  const [runResult, setRunResult] = useState<ReportRunResponse | null>(null);

  useEffect(() => {
    let active = true;
    listReports()
      .then((responses) => {
        if (!active) return;
        const loaded: ReportRecord[] = responses.map((response) => {
          const configuration = response.sections.find((section) => section.title === "Research configuration")?.content ?? "";
          const windowMatch = configuration.match(/Requested evaluation period:\s*(.+?)\s+through\s+(.+?)(?:\n|$)/);
          const toLocalInput = (value?: string) => {
            if (!value) return "";
            const date = new Date(value);
            if (Number.isNaN(date.getTime())) return "";
            const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000);
            return local.toISOString().slice(0, 16);
          };
          return {
            response,
            request: response.request ?? {
              ...EMPTY_FORM,
              experiment_name: response.experiment_name,
              dataset_name: response.dataset_name,
              report_type: response.report_type,
              start_timestamp: toLocalInput(windowMatch?.[1]),
              end_timestamp: toLocalInput(windowMatch?.[2]),
            },
          };
        });
        setRecords(loaded);
        setSelectedIndex(loaded.length ? 0 : null);
      })
      .catch((loadError) => {
        if (active) setError(getApiErrorMessage(loadError, "Unable to load saved reports."));
      });
    return () => { active = false; };
  }, []);

  const filteredRecords = useMemo(() => {
    const query = search.trim().toLowerCase();

    if (!query) {
      return records;
    }

    return records.filter((record) => {
      const { response, request } = record;

      return [
        response.experiment_name,
        response.dataset_name,
        response.report_type,
        response.status,
        request.start_timestamp,
        request.end_timestamp,
      ]
        .join(" ")
        .toLowerCase()
        .includes(query);
    });
  }, [records, search]);

  const selectedRecord =
    selectedIndex !== null ? records[selectedIndex] : null;

  const acceptedCount = records.filter(
    (record) => record.response.status === "accepted",
  ).length;

  const outputCount = records.filter(
    (record) => record.response.sections.length > 0,
  ).length;

  const totalSections = records.reduce(
    (total, record) => total + record.response.sections.length,
    0,
  );

  function openCreateModal() {
    setError("");
    setForm(EMPTY_FORM);
    setIsModalOpen(true);
  }

  function closeCreateModal() {
    if (!isSubmitting) {
      setIsModalOpen(false);
    }
  }

  function updateForm<K extends keyof ReportRequest>(
    key: K,
    value: ReportRequest[K],
  ) {
    setForm((current) => ({
      ...current,
      [key]: value,
    }));
  }

  function toggleScope(key: keyof ReportRequest) {
    const value = form[key];

    if (typeof value !== "boolean") {
      return;
    }

    updateForm(key, !value);
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();

    setError("");
    setRunResult(null);

    if (!form.experiment_name.trim()) {
      setError("Experiment name is required.");
      return;
    }

    if (!form.dataset_name.trim()) {
      setError("Dataset name is required.");
      return;
    }

    if (!form.report_type.trim()) {
      setError("Report type is required.");
      return;
    }

    if (!form.start_timestamp || !form.end_timestamp) {
      setError("Start and end timestamps are required.");
      return;
    }

    if (
      new Date(form.start_timestamp).getTime() >
      new Date(form.end_timestamp).getTime()
    ) {
      setError("Start timestamp must be before or equal to the end timestamp.");
      return;
    }

    if (getScopeCount(form) === 0) {
      setError("Select at least one report scope.");
      return;
    }

    setIsSubmitting(true);

    try {
      const response = await createReport({
        ...form,
        experiment_name: form.experiment_name.trim(),
        dataset_name: form.dataset_name.trim(),
        report_type: form.report_type.trim(),
      });

      const record: ReportRecord = {
        response,
        request: {
          ...form,
          experiment_name: form.experiment_name.trim(),
          dataset_name: form.dataset_name.trim(),
          report_type: form.report_type.trim(),
        },
      };

      setRecords((current) => {
        const next = [...current];
        next.push(record);
        return next;
      });

      setSelectedIndex(records.length);
      setIsModalOpen(false);
      setForm(EMPTY_FORM);
    } catch (requestError) {
      const message = getApiErrorMessage(requestError, "Unable to register the report.");
      if (message.toLowerCase().includes("already exists") || message.includes("409")) {
        try {
          const existing = await getReport(form.experiment_name.trim(), form.report_type.trim());
          const recovered: ReportRecord = {
            response: existing,
            request: { ...form, experiment_name: form.experiment_name.trim(), dataset_name: existing.dataset_name, report_type: form.report_type.trim() },
          };
          setRecords((current) => {
            const index = current.findIndex((item) => item.response.experiment_name === existing.experiment_name && item.response.report_type === existing.report_type);
            if (index >= 0) return current.map((item, i) => i === index ? recovered : item);
            return [...current, recovered];
          });
          setSelectedIndex((current) => current === null ? records.length : current);
          setIsModalOpen(false);
          setError("");
        } catch {
          setError(message);
        }
      } else {
        setError(message);
      }
    } finally {
      setIsSubmitting(false);
    }
  }

  async function refreshSelectedReport() {
    if (!selectedRecord || selectedIndex === null) {
      return;
    }

    setError("");
    setIsRefreshing(true);

    try {
      const response = await getReport(
        selectedRecord.response.experiment_name,
        selectedRecord.response.report_type,
      );

      setRecords((current) => {
        const next = [...current];

        next[selectedIndex] = {
          ...next[selectedIndex],
          response,
        };

        return next;
      });

      setRunResult(null);
    } catch (requestError) {
      setError(
        getApiErrorMessage(
          requestError,
          "Unable to retrieve the registered report.",
        ),
      );
    } finally {
      setIsRefreshing(false);
    }
  }

  async function executeSelectedReport() {
    if (!selectedRecord) {
      return;
    }

    setError("");
    setRunResult(null);
    setIsRunning(true);

    try {
      const result = await runReport(selectedRecord.request);

      // The run endpoint returns workflow status; reload the persisted report
      // so the selected panel immediately displays the newly generated sections.
      if (selectedIndex !== null) {
        try {
          const refreshed = await getReport(
            selectedRecord.response.experiment_name,
            selectedRecord.response.report_type,
          );
          setRecords((current) => current.map((record, index) =>
            index === selectedIndex ? { ...record, response: refreshed } : record,
          ));
        } catch {
          // Keep the run result visible even if the follow-up read is temporarily unavailable.
        }
      }

      setRunResult(result);
    } catch (requestError) {
      setError(
        getApiErrorMessage(
          requestError,
          "Unable to run the report.",
        ),
      );
    } finally {
      setIsRunning(false);
    }
  }

  function selectRecord(record: ReportRecord) {
    const index = records.indexOf(record);

    if (index !== -1) {
      setSelectedIndex(index);
      setError("");
      setRunResult(null);
    }
  }

  return (
    <main className="reports-page page-shell">
      <section className="reports-hero">
        <div className="reports-hero-copy">
          <div className="page-eyebrow">
            <FileBarChart size={15} />
            Research Reporting
          </div>

          <h1>Reports &amp; Research Output</h1>

          <p>
            Register research reports, define the analysis scope, retrieve
            generated sections, and execute the reporting workflow from one
            controlled workspace.
          </p>

          <div className="reports-hero-actions">
            <button
              type="button"
              className="primary-button"
              onClick={openCreateModal}
            >
              <Plus size={17} />
              Create report
            </button>

            <div className="reports-hero-note">
              <ShieldCheck size={16} />
              Research outputs are sourced from the reporting engine.
            </div>
          </div>
        </div>

        <div className="reports-hero-visual" aria-hidden="true">
          <div className="report-orbit report-orbit-one" />
          <div className="report-orbit report-orbit-two" />
          <div className="report-orbit report-orbit-three" />

          <div className="report-visual-core">
            <FileText size={31} />
            <span>REPORT</span>
          </div>
        </div>
      </section>

      {error && (
        <div className="reports-alert" role="alert">
          <AlertCircle size={18} />
          <div>
            <strong>Action could not be completed</strong>
            <span>{error}</span>
          </div>

          <button
            type="button"
            className="icon-button"
            onClick={() => setError("")}
            aria-label="Dismiss error"
          >
            <X size={16} />
          </button>
        </div>
      )}

      <section className="report-stat-grid">
        <article className="report-stat-card">
          <div className="report-stat-icon">
            <ClipboardList size={20} />
          </div>
          <div>
            <span>REGISTERED</span>
            <strong>{records.length}</strong>
            <small>Reports in this workspace</small>
          </div>
        </article>

        <article className="report-stat-card">
          <div className="report-stat-icon">
            <CheckCircle2 size={20} />
          </div>
          <div>
            <span>ACCEPTED</span>
            <strong>{acceptedCount}</strong>
            <small>Accepted report registrations</small>
          </div>
        </article>

        <article className="report-stat-card">
          <div className="report-stat-icon">
            <Layers3 size={20} />
          </div>
          <div>
            <span>OUTPUT SECTIONS</span>
            <strong>{totalSections}</strong>
            <small>Returned sections across reports</small>
          </div>
        </article>

        <article className="report-stat-card">
          <div className="report-stat-icon">
            <Sparkles size={20} />
          </div>
          <div>
            <span>WITH OUTPUT</span>
            <strong>{outputCount}</strong>
            <small>Reports containing sections</small>
          </div>
        </article>
      </section>

      <section className="reports-toolbar">
        <div className="reports-toolbar-heading">
          <div>
            <span className="section-kicker">REPORT REGISTER</span>
            <h2>Research reports</h2>
          </div>

          <p>
            Saved reports from the reporting database are shown here.
          </p>
        </div>

        <div className="reports-toolbar-actions">
          <label className="search-field">
            <FileText size={16} />
            <input
              type="search"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search reports..."
            />
          </label>

          <button
            type="button"
            className="secondary-button"
            onClick={openCreateModal}
          >
            <Plus size={16} />
            New report
          </button>
        </div>
      </section>

      <section className="reports-workspace">
        <div className="reports-list-panel">
          {filteredRecords.length === 0 ? (
            <div className="reports-empty-state">
              <div className="reports-empty-icon">
                <FileBarChart size={28} />
              </div>

              <h3>
                {records.length === 0
                  ? "No reports registered yet"
                  : "No matching reports"}
              </h3>

              <p>
                {records.length === 0
                  ? "Create a report registration to define the research output you want the reporting engine to produce."
                  : "Try another experiment, dataset, or report-type search."}
              </p>

              {records.length === 0 && (
                <button
                  type="button"
                  className="primary-button"
                  onClick={openCreateModal}
                >
                  <Plus size={16} />
                  Register first report
                </button>
              )}
            </div>
          ) : (
            <div className="reports-list">
              {filteredRecords.map((record) => {
                const index = records.indexOf(record);
                const isSelected = index === selectedIndex;

                return (
                  <button
                    type="button"
                    key={`${record.response.experiment_name}-${record.response.report_type}-${index}`}
                    className={`report-list-item ${
                      isSelected ? "is-selected" : ""
                    }`}
                    onClick={() => selectRecord(record)}
                  >
                    <div className="report-list-item-icon">
                      <FileText size={19} />
                    </div>

                    <div className="report-list-item-main">
                      <div className="report-list-item-topline">
                        <strong>{record.response.report_type}</strong>

                        <span
                          className={`status-pill status-${record.response.status}`}
                        >
                          {record.response.status}
                        </span>
                      </div>

                      <span className="report-list-item-experiment">
                        {record.response.experiment_name}
                      </span>

                      <span className="report-list-item-meta">
                        {record.response.dataset_name}
                        <span>•</span>
                        {getScopeCount(record.request)} scope areas
                      </span>
                    </div>

                    <div className="report-list-item-arrow">
                      →
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <aside className="reports-context-panel">
          {!selectedRecord ? (
            <div className="reports-context-empty">
              <div className="reports-context-empty-icon">
                <Target size={23} />
              </div>

              <span className="section-kicker">REPORT CONTEXT</span>

              <h3>Select a report</h3>

              <p>
                Choose a registered report from the register to inspect its
                configuration, returned sections, and execution state.
              </p>
            </div>
          ) : (
            <>
              <div className="reports-context-header">
                <div>
                  <span className="section-kicker">SELECTED REPORT</span>
                  <h2>{selectedRecord.response.report_type}</h2>
                </div>

                <span
                  className={`status-pill status-${selectedRecord.response.status}`}
                >
                  {selectedRecord.response.status}
                </span>
              </div>

              <div className="reports-context-actions">
                <button
                  type="button"
                  className="secondary-button compact"
                  onClick={refreshSelectedReport}
                  disabled={isRefreshing}
                >
                  <RefreshCw
                    size={15}
                    className={isRefreshing ? "spin" : ""}
                  />
                  {isRefreshing ? "Refreshing..." : "Refresh"}
                </button>

                <button
                  type="button"
                  className="secondary-button compact"
                  onClick={() => downloadReportPdf(selectedRecord.response, selectedRecord.request)}
                  disabled={selectedRecord.response.sections.length === 0}
                  title={selectedRecord.response.sections.length === 0 ? "Generate the report before downloading" : "Download report as PDF"}
                >
                  <Download size={15} />
                  Download PDF
                </button>

                <button
                  type="button"
                  className="primary-button compact"
                  onClick={executeSelectedReport}
                  disabled={isRunning}
                >
                  <FlaskConical size={15} />
                  {isRunning ? "Running..." : "Run report"}
                </button>
              </div>

              <div className="report-detail-grid">
                <div className="report-detail-item">
                  <span>Experiment</span>
                  <strong>{selectedRecord.response.experiment_name}</strong>
                </div>

                <div className="report-detail-item">
                  <span>Dataset</span>
                  <strong>{selectedRecord.response.dataset_name}</strong>
                </div>

                <div className="report-detail-item">
                  <span>Generated</span>
                  <strong>
                    {formatDateTime(selectedRecord.response.generated_at)}
                  </strong>
                </div>

                <div className="report-detail-item">
                  <span>Analysis window</span>
                  <strong>
                    {formatDateTime(
                      selectedRecord.request.start_timestamp,
                    )}{" "}
                    →{" "}
                    {formatDateTime(selectedRecord.request.end_timestamp)}
                  </strong>
                </div>
              </div>

              <div className="report-scope-section">
                <div className="report-section-heading">
                  <div>
                    <span className="section-kicker">ANALYSIS SCOPE</span>
                    <h3>Included components</h3>
                  </div>

                  <span className="scope-count">
                    {getScopeCount(selectedRecord.request)}/5
                  </span>
                </div>

                <div className="report-scope-grid">
                  <ScopeItem
                    label="Forecasts"
                    enabled={selectedRecord.request.include_forecasts}
                    icon={<Gauge size={16} />}
                  />

                  <ScopeItem
                    label="Risk"
                    enabled={selectedRecord.request.include_risk}
                    icon={<ShieldCheck size={16} />}
                  />

                  <ScopeItem
                    label="Portfolio"
                    enabled={selectedRecord.request.include_portfolio}
                    icon={<BarChart3 size={16} />}
                  />

                  <ScopeItem
                    label="Stress"
                    enabled={selectedRecord.request.include_stress}
                    icon={<Target size={16} />}
                  />

                  <ScopeItem
                    label="Statistical tests"
                    enabled={
                      selectedRecord.request.include_statistical_tests
                    }
                    icon={<FlaskConical size={16} />}
                  />
                </div>
              </div>

              <div className="report-output-section">
                <div className="report-section-heading">
                  <div>
                    <span className="section-kicker">REPORT OUTPUT</span>
                    <h3>Generated sections</h3>
                  </div>

                  <span className="scope-count">
                    {selectedRecord.response.sections.length}
                  </span>
                </div>

                {selectedRecord.response.sections.length === 0 ? (
                  <div className="report-output-empty">
                    <FileCheck2 size={20} />

                    <div>
                      <strong>No sections returned</strong>
                      <p>
                        The registered report currently contains no generated
                        sections.
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="report-sections">
                    {selectedRecord.response.sections.map(
                      (section, sectionIndex) => (
                        <article
                          className="report-section-card"
                          key={`${section.title}-${sectionIndex}`}
                        >
                          <div className="report-section-card-header">
                            <div className="report-section-number">
                              {String(sectionIndex + 1).padStart(2, "0")}
                            </div>

                            <div>
                              <h4>{section.title}</h4>
                            </div>
                          </div>

                          <ReportSectionContent title={section.title} content={section.content} />

                          {section.title !== "Out-of-sample forecast evidence" && Object.keys(section.metrics).length > 0 && (
                            <div className="report-metrics">
                              {Object.entries(section.metrics).map(
                                ([metric, value]) => (
                                  <div
                                    className="report-metric"
                                    key={metric}
                                  >
                                    <span>{metric}</span>
                                    <strong>
                                      {formatMetric(value)}
                                    </strong>
                                  </div>
                                ),
                              )}
                            </div>
                          )}
                        </article>
                      ),
                    )}
                  </div>
                )}
              </div>

              {runResult && (
                <div className="report-run-result">
                  <div className="report-run-result-header">
                    <div>
                      <span className="section-kicker">RUN RESULT</span>
                      <h3>Reporting workflow</h3>
                    </div>

                    <span
                      className={`status-pill status-${runResult.status}`}
                    >
                      {runResult.status}
                    </span>
                  </div>

                  {runResult.conclusion ? (
                    <div className="report-conclusion">
                      <div className="report-conclusion-row">
                        <span>Research question</span>
                        <p>{runResult.conclusion.research_question}</p>
                      </div>

                      <div className="report-conclusion-row">
                        <span>Null hypothesis</span>
                        <p>{runResult.conclusion.null_hypothesis}</p>
                      </div>

                      <div className="report-conclusion-row">
                        <span>Alternative hypothesis</span>
                        <p>
                          {runResult.conclusion.alternative_hypothesis}
                        </p>
                      </div>

                      <div className="report-conclusion-row">
                        <span>Conclusion</span>
                        <p>{runResult.conclusion.conclusion}</p>
                      </div>

                      <div className="report-conclusion-significance">
                        <div>
                          <span>Statistical significance</span>
                          <strong>
                            {runResult.conclusion.statistical_significance}
                          </strong>
                        </div>

                        <div>
                          <span>Economic significance</span>
                          <strong>
                            {runResult.conclusion.economic_significance}
                          </strong>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <p className="report-run-status">
                      The reporting workflow returned{" "}
                      <strong>{runResult.status}</strong>.
                    </p>
                  )}
                </div>
              )}

              <div className="report-context-footer">
                <History size={15} />
                <span>
                  Registered at{" "}
                  {formatDateTime(selectedRecord.response.generated_at)}
                </span>
              </div>
            </>
          )}
        </aside>
      </section>

      {isModalOpen && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) {
              closeCreateModal();
            }
          }}
        >
          <div
            className="modal-card report-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="create-report-title"
          >
            <div className="modal-header">
              <div>
                <span className="section-kicker">NEW REPORT</span>
                <h2 id="create-report-title">
                  Register Research Output
                </h2>
                <p>
                  Define the experiment, reporting window, type, and analysis
                  components.
                </p>
              </div>

              <button
                type="button"
                className="icon-button"
                onClick={closeCreateModal}
                disabled={isSubmitting}
                aria-label="Close report form"
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="report-form-body">
                <div className="report-form-grid">
                  <label className="form-field">
                    <span>Experiment name</span>
                    <input
                      type="text"
                      value={form.experiment_name}
                      onChange={(event) =>
                        updateForm(
                          "experiment_name",
                          event.target.value,
                        )
                      }
                      placeholder="e.g. avf_walk_forward_v1"
                    />
                  </label>

                  <label className="form-field">
                    <span>Dataset name</span>
                    <input
                      type="text"
                      value={form.dataset_name}
                      onChange={(event) =>
                        updateForm(
                          "dataset_name",
                          event.target.value,
                        )
                      }
                      placeholder="e.g. market_data_daily"
                    />
                  </label>
                </div>

                <label className="form-field">
                  <span>Report type</span>
                  <input
                    type="text"
                    value={form.report_type}
                    onChange={(event) =>
                      updateForm(
                        "report_type",
                        event.target.value,
                      )
                    }
                    placeholder="e.g. full_research_report"
                  />

                  <div className="report-type-suggestions">
                    {REPORT_TYPE_SUGGESTIONS.map((suggestion) => (
                      <button
                        type="button"
                        key={suggestion.value}
                        className={
                          form.report_type === suggestion.value
                            ? "suggestion-chip is-active"
                            : "suggestion-chip"
                        }
                        onClick={() =>
                          updateForm("report_type", suggestion.value)
                        }
                      >
                        {suggestion.label}
                      </button>
                    ))}
                  </div>
                </label>

                <div className="report-form-grid">
                  <label className="form-field">
                    <span>Start timestamp</span>
                    <input
                      type="datetime-local"
                      value={form.start_timestamp}
                      onChange={(event) =>
                        updateForm(
                          "start_timestamp",
                          event.target.value,
                        )
                      }
                    />
                  </label>

                  <label className="form-field">
                    <span>End timestamp</span>
                    <input
                      type="datetime-local"
                      value={form.end_timestamp}
                      onChange={(event) =>
                        updateForm(
                          "end_timestamp",
                          event.target.value,
                        )
                      }
                    />
                  </label>
                </div>

                <div className="report-scope-form">
                  <div className="report-form-heading">
                    <div>
                      <span className="section-kicker">REPORT SCOPE</span>
                      <h3>Include analysis components</h3>
                    </div>

                    <span>
                      {getScopeCount(form)}/5 selected
                    </span>
                  </div>

                  <div className="report-scope-form-grid">
                    <ScopeToggle
                      label="Forecasts"
                      description="Volatility forecasts and model outputs"
                      enabled={form.include_forecasts}
                      icon={<Gauge size={18} />}
                      onClick={() =>
                        toggleScope("include_forecasts")
                      }
                    />

                    <ScopeToggle
                      label="Risk"
                      description="VaR, Expected Shortfall and risk analysis"
                      enabled={form.include_risk}
                      icon={<ShieldCheck size={18} />}
                      onClick={() =>
                        toggleScope("include_risk")
                      }
                    />

                    <ScopeToggle
                      label="Portfolio"
                      description="Portfolio decisions and performance"
                      enabled={form.include_portfolio}
                      icon={<BarChart3 size={18} />}
                      onClick={() =>
                        toggleScope("include_portfolio")
                      }
                    />

                    <ScopeToggle
                      label="Stress"
                      description="Stress and robustness analysis"
                      enabled={form.include_stress}
                      icon={<Target size={18} />}
                      onClick={() =>
                        toggleScope("include_stress")
                      }
                    />

                    <ScopeToggle
                      label="Statistical tests"
                      description="Research significance and validation"
                      enabled={form.include_statistical_tests}
                      icon={<FlaskConical size={18} />}
                      onClick={() =>
                        toggleScope(
                          "include_statistical_tests",
                        )
                      }
                    />
                  </div>
                </div>
              </div>

              <div className="modal-footer">
                <button
                  type="button"
                  className="secondary-button"
                  onClick={closeCreateModal}
                  disabled={isSubmitting}
                >
                  Cancel
                </button>

                <button
                  type="submit"
                  className="primary-button"
                  disabled={isSubmitting}
                >
                  <FileCheck2 size={16} />
                  {isSubmitting
                    ? "Registering..."
                    : "Register report"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </main>
  );
}

function ScopeItem({
  label,
  enabled,
  icon,
}: {
  label: string;
  enabled: boolean;
  icon: React.ReactNode;
}) {
  return (
    <div
      className={`report-scope-item ${
        enabled ? "is-enabled" : "is-disabled"
      }`}
    >
      <div className="report-scope-item-icon">{icon}</div>

      <div>
        <strong>{label}</strong>
        <span>{enabled ? "Included" : "Excluded"}</span>
      </div>

      <div className="report-scope-state">
        {enabled ? <CheckCircle2 size={15} /> : <X size={15} />}
      </div>
    </div>
  );
}

function ScopeToggle({
  label,
  description,
  enabled,
  icon,
  onClick,
}: {
  label: string;
  description: string;
  enabled: boolean;
  icon: React.ReactNode;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      className={`report-scope-toggle ${
        enabled ? "is-enabled" : ""
      }`}
      onClick={onClick}
    >
      <div className="report-scope-toggle-icon">{icon}</div>

      <div className="report-scope-toggle-content">
        <strong>{label}</strong>
        <span>{description}</span>
      </div>

      <div className="report-scope-toggle-check">
        {enabled && <CheckCircle2 size={18} />}
      </div>
    </button>
  );
}