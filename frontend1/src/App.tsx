import { lazy, Suspense, useEffect } from "react";
import { BrowserRouter, Link, Route, Routes, useLocation } from "react-router-dom";
import { ArrowLeft, Compass } from "lucide-react";
import AppShell from "./components/layout/AppShell";

const Overview = lazy(() => import("./pages/Overview"));
const Datasets = lazy(() => import("./pages/Datasets"));
const Experiments = lazy(() => import("./pages/Experiments"));
const Forecasts = lazy(() => import("./pages/Forecasts"));
const Risk = lazy(() => import("./pages/Risk"));
const Portfolios = lazy(() => import("./pages/Portfolios"));
const Stress = lazy(() => import("./pages/Stress"));
const Reports = lazy(() => import("./pages/Reports"));

const PAGE_META: Record<string, { title: string; description: string }> = {
  "/": { title: "AVF-TRPDE | Quantitative Research Engine", description: "Adaptive volatility forecasting, tail-risk measurement and portfolio decision research using reproducible market evidence." },
  "/datasets": { title: "Datasets | AVF-TRPDE", description: "Register, validate and inspect market datasets for quantitative volatility and portfolio research." },
  "/experiments": { title: "Experiments | AVF-TRPDE", description: "Configure and evaluate volatility forecasting experiments with walk-forward validation." },
  "/forecasts": { title: "Forecasts | AVF-TRPDE", description: "Review out-of-sample volatility forecasts and compare EWMA, GJR-GARCH, XGBoost and regime-aware models." },
  "/risk": { title: "Risk Engine | AVF-TRPDE", description: "Analyze Value at Risk, Expected Shortfall, exception backtests and tail-risk forecast diagnostics." },
  "/portfolios": { title: "Portfolios | AVF-TRPDE", description: "Evaluate portfolio strategies, risk targeting, allocations and transaction-cost effects." },
  "/stress": { title: "Stress Testing | AVF-TRPDE", description: "Explore historical and hypothetical market stress scenarios for saved portfolio research." },
  "/reports": { title: "Research Reports | AVF-TRPDE", description: "Generate and review structured quantitative research reports from persisted experiment results." },
};

function RouteMetadata() {
  const { pathname } = useLocation();

  useEffect(() => {
    const meta = PAGE_META[pathname] ?? {
      title: "Page not found | AVF-TRPDE",
      description: "The requested AVF-TRPDE page could not be found.",
    };
    document.title = meta.title;

    let description = document.querySelector<HTMLMetaElement>('meta[name="description"]');
    if (!description) {
      description = document.createElement("meta");
      description.name = "description";
      document.head.appendChild(description);
    }
    description.content = meta.description;

    let canonical = document.querySelector<HTMLLinkElement>('link[rel="canonical"]');
    if (!canonical) {
      canonical = document.createElement("link");
      canonical.rel = "canonical";
      document.head.appendChild(canonical);
    }
    canonical.href = `${window.location.origin}${pathname === "/" ? "/" : pathname}`;
  }, [pathname]);

  return null;
}

function RouteLoading() {
  return (
    <div className="page route-loading" role="status" aria-live="polite" aria-label="Loading research module">
      <div className="loading-kicker" />
      <div className="loading-title" />
      <div className="loading-copy" />
      <div className="loading-grid"><span /><span /><span /></div>
      <span className="loading-message">Loading research module…</span>
    </div>
  );
}

function NotFound() {
  return (
    <main className="page not-found-page">
      <div className="not-found-card">
        <div className="not-found-icon"><Compass size={25} strokeWidth={1.7} /></div>
        <p className="page-eyebrow">HTTP 404 · ROUTE NOT FOUND</p>
        <h1>This page doesn’t exist.</h1>
        <p className="not-found-copy">The address may be incorrect, or the page may have moved. Your datasets, experiments and saved research are not affected.</p>
        <Link className="not-found-link" to="/"><ArrowLeft size={15} /> Return to overview</Link>
      </div>
    </main>
  );
}

function App() {
  return (
    <BrowserRouter>
      <RouteMetadata />
      <AppShell>
        <Suspense fallback={<RouteLoading />}>
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/experiments" element={<Experiments />} />
            <Route path="/forecasts" element={<Forecasts />} />
            <Route path="/risk" element={<Risk />} />
            <Route path="/portfolios" element={<Portfolios />} />
            <Route path="/stress" element={<Stress />} />
            <Route path="/reports" element={<Reports />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </Suspense>
      </AppShell>
    </BrowserRouter>
  );
}

export default App;
