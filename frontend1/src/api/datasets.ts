import { apiClient } from "./client";
import type {
  DatasetListResponse,
  DatasetRequest,
  DatasetResponse,
  DatasetValidationResponse,
  DatasetQualityReport,
} from "../types/api";

export async function createDataset(
  payload: DatasetRequest,
): Promise<DatasetResponse> {
  const response = await apiClient.post<DatasetResponse>(
    "/datasets",
    payload,
  );

  return response.data;
}

export interface DatasetValidationRequest {
  name: string;
  source: string;
  frequency: string;
  assets: string[];
}

export async function validateDataset(
  payload: DatasetValidationRequest,
): Promise<DatasetValidationResponse> {
  const response = await apiClient.post<DatasetValidationResponse>(
    "/datasets/validate",
    payload,
  );

  return response.data;
}

export async function getDatasets(): Promise<DatasetListResponse> {
  const response =
    await apiClient.get<DatasetListResponse>("/datasets");

  return response.data;
}

export async function uploadDataset(
  file: File,
  name: string,
  frequency: string,
  uploadToken: string,
  sourceFormat = "canonical",
  symbol = "",
): Promise<DatasetResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("name", name);
  form.append("frequency", frequency);
  // Multi-asset Parquet uses the same canonical OHLCV backend contract.
  form.append(
    "source_format",
    sourceFormat === "multi_asset_parquet" ? "canonical" : sourceFormat,
  );
  if (symbol.trim()) form.append("symbol", symbol.trim());
  const response = await apiClient.post<DatasetResponse>(
    "/datasets/upload",
    form,
    {
      headers: {
        "Content-Type": "multipart/form-data",
        "X-Dataset-Upload-Token": uploadToken,
      },
    },
  );
  return response.data;
}

export async function getDatasetQualityReport(
  name: string,
): Promise<DatasetQualityReport> {
  const response = await apiClient.get<DatasetQualityReport>(
    "/datasets/" + encodeURIComponent(name) + "/quality",
  );
  return response.data;
}

export async function deleteDataset(name: string): Promise<void> {
  await apiClient.delete("/datasets/" + encodeURIComponent(name));
}
