import { apiClient } from "./client";

export interface RiskRequest {
  experiment_name: string;
  dataset_name: string;
  model: string;
  assets: string[];
  confidence_levels: number[];
  start_timestamp: string;
  end_timestamp: string;
}

export interface RiskPoint {
  timestamp: string;
  asset_id: string;
  var_95: number;
  var_99: number;
  es_95: number;
}

export interface RiskResponse {
  experiment_name: string;
  dataset_name: string;
  model: string;
  risk_points: RiskPoint[];
  observation_count: number;
  asset_count: number;
  status: string;
  request_config?: RiskRequest | null;
}

export interface RiskBacktestResult {
  model: string;
  asset_id: string;
  confidence_level: number;
  measure: string;
  observations: number;
  violations: number;
  violation_rate: number;
  statistic: number | null;
  p_value: number | null;
  independence_statistic: number | null;
  independence_p_value: number | null;
  conditional_coverage_statistic: number | null;
  conditional_coverage_p_value: number | null;
}

export interface RiskBacktestResponse {
  experiment_name: string;
  results: RiskBacktestResult[];
  observation_count: number;
  asset_count: number;
  warnings?: string[];
}

export interface RiskComparisonItem {
  model: string;
  var_95: number;
  var_99: number;
  es_95: number;
}

export interface RiskComparisonResponse {
  experiment_name: string;
  models: RiskComparisonItem[];
  observation_count: number;
  asset_count: number;
}

export async function listRiskAnalyses(): Promise<RiskResponse[]> {
  const response = await apiClient.get<RiskResponse[]>("/risk");
  return response.data;
}

export async function createRiskAnalysis(payload: RiskRequest): Promise<RiskResponse> {
  const response = await apiClient.post<RiskResponse>("/risk", payload);
  return response.data;
}

export async function getRiskAnalysis(experimentName: string, model?: string): Promise<RiskResponse> {
  const response = await apiClient.get<RiskResponse>(
    `/risk/${encodeURIComponent(experimentName)}`,
    { params: model ? { model } : undefined },
  );
  return response.data;
}

export async function backtestRisk(payload: RiskRequest): Promise<RiskBacktestResponse> {
  const response = await apiClient.post<RiskBacktestResponse>("/risk/backtest", payload);
  return response.data;
}

export async function compareRisk(payload: RiskRequest): Promise<RiskComparisonResponse> {
  const response = await apiClient.post<RiskComparisonResponse>("/risk/compare", payload);
  return response.data;
}


export interface RiskEvaluationResult {
  asset_id: string;
  model: string;
  confidence_level: number;
  measure: string;
  observations: number;
  expected_exception_rate: number;
  observed_exception_rate: number;
  coverage_error: number;
  mean_var_loss_forecast: number;
  mean_realized_loss: number;
  var_quantile_score: number;
  exception_count: number;
  mean_exception_excess_loss: number | null;
  mean_es_forecast?: number;
  realized_tail_mean_loss?: number | null;
  es_calibration_error?: number | null;
  es_calibration_status?: string;
}

export interface RiskEvaluationResponse {
  experiment_name: string;
  dataset_name: string;
  model: string;
  observation_count: number;
  asset_count: number;
  results: RiskEvaluationResult[];
  interpretation: Record<string, string>;
}

export interface SavedRiskResearch {
  experiment_name: string;
  model: string;
  backtest: RiskBacktestResponse | null;
  evaluation: RiskEvaluationResponse | null;
}

export async function runPersistentRiskBacktest(payload: RiskRequest): Promise<RiskBacktestResponse> {
  const response = await apiClient.post<RiskBacktestResponse>("/risk/research/backtest", payload);
  return response.data;
}

export async function evaluateRiskForecasts(payload: RiskRequest): Promise<RiskEvaluationResponse> {
  const response = await apiClient.post<RiskEvaluationResponse>("/risk/research/evaluate", payload);
  return response.data;
}

export async function getSavedRiskResearch(experimentName: string, model: string): Promise<SavedRiskResearch> {
  const response = await apiClient.get<SavedRiskResearch>(
    `/risk/research/${encodeURIComponent(experimentName)}/${encodeURIComponent(model)}`,
  );
  return response.data;
}
