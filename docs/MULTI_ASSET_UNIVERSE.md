# Multi-asset hourly universe

## What this workflow builds

The GitHub Actions workflow **Build multi-asset hourly universe** downloads Binance Vision Spot monthly 1-hour klines for:

- BTCUSDT
- ETHUSDT
- BNBUSDT
- SOLUSDT
- XRPUSDT

It validates a common UTC hourly index, duplicate-free asset/timestamp keys, OHLCV relationships, and at least 1,095 days of common history by default. The default start date is 2023-04-01 because the March 2023 monthly archives contain an incomplete hourly observation for all five symbols. Starting after that month preserves a continuous hourly series without filling or imputing missing bars. Any later missing archive, missing asset, or synchronization failure stops the build.

## Build without a local checkout

1. Open the repository's **Actions** tab.
2. Select **Build multi-asset hourly universe**.
3. Choose **Run workflow**. Keep the default start date (`2023-04-01`) and minimum history (`1095` days) unless the research scope has explicitly changed.
4. Wait for the run to complete successfully.
5. Download the `binance-spot-1h-multi-asset` artifact from that run and extract the Parquet file.

The workflow fails if the generated Parquet exceeds the deployed dataset upload endpoint's 25 MB limit.

## Register the dataset in AVF-TRPDE

Open the production AVF-TRPDE Datasets page and upload the extracted file using:

- Dataset name: `binance-spot-1h-multi-asset-2023-present`
- Input format: **Canonical OHLCV CSV/Parquet**
- Frequency: **Hourly (1h)**
- Upload access token: the existing Render dataset upload token

The dataset page uploads the file to the configured private Supabase Storage bucket and registers metadata. Do not use metadata-only registration.

## Research gate

Do not start multi-asset experiments until the registered dataset shows all five assets and the expected row count/date range. Run the dataset quality assessment first. The strict synchronization validator in the builder is the authoritative gate; a successful upload alone does not prove that the data has no hourly gaps.

The workflow artifact is retained for three days. Supabase Storage is the durable copy after successful upload; the GitHub artifact is only a temporary transfer.
