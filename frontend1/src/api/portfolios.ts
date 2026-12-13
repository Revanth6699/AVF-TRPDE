import { apiClient } from "./client";

export type PortfolioStrategy = "static" | "buy_and_hold" | "risk_targeted" | "mean_variance";
export type ForecastModel = "EWMA" | "GJR-GARCH" | "XGBoost" | "Regime-XGBoost";

export interface PortfolioRequest {
  experiment_name: string;
  dataset_name: string;
  strategy: PortfolioStrategy;
  model: ForecastModel;
  assets: string[];
  start_timestamp: string;
  end_timestamp: string;
  volatility_target: number;
  max_position: number;
  max_turnover: number;
  transaction_cost: number;
  risk_aversion: number;
}

export interface PortfolioPosition {
  timestamp: string;
  asset_id: string;
  weight: number;
}

export interface PortfolioResponse {
  experiment_name: string;
  dataset_name: string;
  strategy: PortfolioStrategy;
  model: ForecastModel | null;
  positions: PortfolioPosition[];
  observation_count: number;
  asset_count: number;
  status: string;
  return_series: Array<Record<string, unknown>>;
  performance: Record<string, number | null>;
  run_id?: string | null;
  created_at?: string | null;
  configuration?: Record<string, string | number | string[] | null>;
}

export interface PortfolioComparisonItem {
  strategy: PortfolioStrategy;
  model: ForecastModel;
  total_return: number | null;
  volatility: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number | null;
  calmar: number | null;
  var_95: number;
  var_99: number;
  es_95: number;
  turnover: number;
  transaction_costs: number;
  gross_pnl: number | null;
  net_pnl: number | null;
}

export interface PortfolioComparisonResponse {
  experiment_name: string;
  strategies: PortfolioComparisonItem[];
  observation_count: number;
  asset_count: number;
}

export async function createPortfolio(
  payload: PortfolioRequest,
): Promise<PortfolioResponse> {
  const response = await apiClient.post<PortfolioResponse>(
    "/portfolios",
    payload,
  );

  return response.data;
}

export async function getPortfolio(
  experimentName: string,
  strategy?: string,
): Promise<PortfolioResponse> {
  const response = await apiClient.get<PortfolioResponse>(
    `/portfolios/${encodeURIComponent(experimentName)}`,
    {
      params: strategy ? { strategy } : undefined,
    },
  );

  return response.data;
}

export async function comparePortfolios(
  payload: PortfolioRequest,
): Promise<PortfolioComparisonResponse> {
  const response = await apiClient.post<PortfolioComparisonResponse>(
    "/portfolios/compare",
    payload,
  );

  return response.data;
}

export async function listPortfolios(): Promise<PortfolioResponse[]> {
  const response = await apiClient.get<PortfolioResponse[]>("/portfolios");
  return response.data;
}

export async function deletePortfolio(record: PortfolioResponse): Promise<void> {
  if (record.run_id) {
    await apiClient.delete(`/portfolios/runs/${encodeURIComponent(record.run_id)}`);
    return;
  }
  await apiClient.delete(`/portfolios/${encodeURIComponent(record.experiment_name)}`, {
    params: { strategy: record.strategy },
  });
}
