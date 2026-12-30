# Multi-Asset Binance Spot Hourly Universe

This document describes the GitHub Actions workflow used to build the five-asset Binance Spot hourly dataset for AVF-TRPDE research.

## 1. Universe definition

The workflow named **Build multi-asset hourly universe** downloads Binance Vision Spot monthly one-hour kline archives for:

- BTCUSDT
- ETHUSDT
- BNBUSDT
- SOLUSDT
- XRPUSDT

The default start date is 1 April 2023. The workflow validates a common UTC hourly index, unique asset/timestamp keys, OHLCV relationships, and at least 1,095 days of common history by default.

The March 2023 monthly archives contain an incomplete hourly observation for all five symbols. The default start date therefore begins after that month rather than filling or imputing missing bars. A missing later archive, missing asset, or synchronization failure causes the build to fail.

## 2. Build the dataset with GitHub Actions

A local checkout is not required to run the workflow.

1. Open the repository's **Actions** tab.
2. Select **Build multi-asset hourly universe**.
3. Select **Run workflow**.
4. Keep the default start date (2023-04-01) and minimum history (1095 days) unless the research scope has explicitly changed.
5. Wait for the workflow to finish successfully.
6. Download the binance-spot-1h-multi-asset artifact from that run and extract the Parquet file.

The workflow fails if the generated Parquet file exceeds the deployed dataset upload endpoint's 25 MB limit.

## 3. Register the generated dataset

Open the deployed AVF-TRPDE Datasets page and upload the extracted Parquet file using the following settings:

| Setting | Value |
|---|---|
| Dataset name | binance-spot-1h-multi-asset-2023-present |
| Input format | Canonical OHLCV CSV/Parquet |
| Frequency | Hourly (1h) |
| Upload destination | Configured private Supabase Storage bucket |
| Upload credential | Existing Render dataset upload token |

Use the file-upload workflow, not metadata-only registration. The upload and metadata registration steps are separate responsibilities.

## 4. Research-readiness gate

Do not start a multi-asset experiment until the registered dataset has been checked for:

- All five expected assets.
- Expected row count and date range.
- A common UTC timestamp index.
- Unique asset/timestamp pairs.
- Valid OHLCV relationships.
- Missing or unexpected hourly observations.

Run the dataset quality assessment before model execution. A successful upload confirms that the file was accepted; it does not independently prove that the data is complete or suitable for a particular research target.

The builder's strict synchronization validation is the authoritative gate for the dataset it produces. Research-time quality checks remain necessary after upload.

## 5. Artifact retention and storage

The GitHub Actions artifact is retained for three days and serves as a temporary transfer. Supabase Storage is the durable copy after a successful upload.

The generated artifact, uploaded dataset, and registered metadata should be treated as separate stages in the data workflow. Record the workflow run and dataset identity when documenting a research experiment so the source can be traced.

## 6. Interpretation note

The documented benchmark report in this repository records a median timestamp gap of approximately 61 hours for the dataset used in that report. Do not assume that a dataset is a complete uninterrupted hourly series merely because its nominal frequency is hourly or because a build workflow exists. Inspect the actual dataset and its quality output for the run being analyzed.
