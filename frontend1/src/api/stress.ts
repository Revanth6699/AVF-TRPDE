import { apiClient } from "./client";

export interface StressRunRequest {
  experiment_name: string;
  strategy: string;
}

export interface StressScenarioResult {
  [key: string]: string | number | boolean | null | undefined;
}

export interface StressRunResponse {
  experiment_name: string;
  strategy: string;
  status: string;
  scenario_count: number;
  total_observations: number;
  results: StressScenarioResult[];
  summary: Record<string, unknown>;
}

export async function runStressAnalysis(payload: StressRunRequest): Promise<StressRunResponse> {
  const response = await apiClient.post<StressRunResponse>("/stress/run", payload);
  return response.data;
}

export async function getStressResults(
  experimentName: string,
  strategy?: string,
): Promise<StressRunResponse[]> {
  const response = await apiClient.get<StressRunResponse[]>(
    `/stress/${encodeURIComponent(experimentName)}`,
    { params: strategy ? { strategy } : undefined },
  );
  return response.data;
}


export interface PortfolioShockScenario {
  name: string;
  immediate_shock: number;
  subsequent_period_return: number;
  horizon_periods: number;
}

export interface PortfolioShockResponse {
  experiment_name: string;
  strategy: string;
  baseline_observations: number;
  baseline_nav_from_initial_capital: number;
  results: Array<{
    scenario: string;
    immediate_shock: number;
    subsequent_period_return: number;
    horizon_periods: number;
    baseline_nav_from_initial_capital: number;
    stressed_nav_from_initial_capital: number;
    incremental_loss_vs_baseline: number;
    incremental_loss_pct_vs_baseline: number;
    stress_loss_pct_vs_initial_capital: number;
  }>;
  method: string;
  limitations: string[];
}

export async function runPortfolioShocks(payload: {
  experiment_name: string;
  strategy: string;
  scenarios: PortfolioShockScenario[];
}): Promise<PortfolioShockResponse> {
  const response = await apiClient.post<PortfolioShockResponse>("/stress/shocks", payload);
  return response.data;
}

export async function getPortfolioShocks(experimentName: string, strategy: string): Promise<PortfolioShockResponse> {
  const response = await apiClient.get<PortfolioShockResponse>(
    `/stress/shocks/${encodeURIComponent(experimentName)}/${encodeURIComponent(strategy)}`,
  );
  return response.data;
}
