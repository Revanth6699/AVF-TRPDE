# Market Data Contract and Ingestion

This document defines the canonical observation schema and the currently documented ingestion behavior in AVF-TRPDE. Its purpose is to make the boundary between source data, normalized research data, and validation explicit.

## 1. Canonical observation schema

The research pipeline uses the following canonical fields.

| Field | Meaning | Validation expectation |
|---|---|---|
| timestamp | Observation time | Must be parseable and normalized consistently. |
| asset_id | Instrument identifier | Must be non-empty; normalized to uppercase. |
| open | Opening price | Numeric and positive. |
| high | High price | Numeric, positive, and not below open, close, or low. |
| low | Low price | Numeric, positive, and not above open or close. |
| close | Closing price | Numeric and positive. |
| volume | Traded volume | Numeric and non-negative. |

The combination of asset_id and timestamp must be unique. Rows are sorted deterministically before research execution.

Example canonical CSV:

    timestamp,asset_id,open,high,low,close,volume
    2025-01-02T09:15:00Z,BTCUSDT,93500,93600,93400,93550,12.5

## 2. Supported ingestion paths

### Canonical CSV and Parquet

Canonical CSV and Parquet files uploaded through POST /datasets/upload must provide the canonical field names listed above.

The upload pipeline validates required fields and basic OHLCV integrity. Research-time resolution applies the relevant dataset checks before the observations are used by an experiment.

### Binance Vision Spot klines

Raw Binance Vision Spot kline CSV files are supported through the dedicated source format:

- Select source_format=binance_vision_spot_klines.
- Supply the instrument symbol.
- Upload the original Binance Vision file without manually editing or reshaping it.

The adapter validates the documented 12-column headerless layout, detects millisecond versus microsecond epoch timestamps by magnitude, and rejects unsupported or ambiguous timestamp units.

The source layout contains:

1. Open time.
2. Open.
3. High.
4. Low.
5. Close.
6. Base-asset volume.
7. Close time.
8. Quote-asset volume.
9. Number of trades.
10. Taker-buy base-asset volume.
11. Taker-buy quote-asset volume.
12. Ignore/reserved field.

The adapter maps open time, OHLC, and base-asset volume into the seven-field canonical schema. The remaining source fields are retained in source metadata or a linked raw/derived artifact rather than being silently treated as canonical model inputs.

The documented storage flow is:

1. Preserve the exact uploaded or downloaded source bytes as a raw artifact.
2. Calculate and persist a SHA-256 checksum for the raw artifact.
3. Parse the documented 12-column layout without guessing or adding headers.
4. Interpret timestamp units explicitly and reject ambiguous values.
5. Map the relevant source fields to the canonical schema.
6. Record symbol, market type, interval, retrieval source, retrieval time, source filename, and adapter version.
7. Validate ordering, duplicates, missing values, price ranges, and volume.
8. Write a derived canonical artifact without modifying the raw source.
9. Exercise the adapter with known source rows and edge-case tests.

The original source is stored under data/raw and the derived canonical CSV under data/uploads, using the source fingerprint. A metadata sidecar records source and adapter details; the research resolver loads the derived artifact.

Support for Binance Vision Spot klines does not imply support for futures klines or other export layouts. Those formats require their own explicit adapters and tests.

### Twelve Data

A Twelve Data loader exists in the backend and requires the relevant provider configuration. Availability of the loader does not mean credentials are configured in every deployment.

## 3. Registration, upload, and validation are different operations

These API operations have distinct responsibilities:

| Operation | Responsibility | What it does not establish |
|---|---|---|
| POST /datasets | Registers dataset metadata. | Does not upload a file, download observations, or prove source accessibility. |
| POST /datasets/upload | Accepts and validates an uploaded data file. | A successful upload alone does not establish that every research assumption is satisfied. |
| POST /datasets/validate | Compares registered metadata fields in the current implementation. | Does not independently re-read and validate the stored file. |
| Research-time resolution | Resolves the stored dataset artifact for an experiment and applies relevant checks. | Does not remove the need to inspect the dataset quality report and evaluation assumptions. |

File-level checks occur during upload and research-time resolution. Do not describe metadata registration as data ingestion or metadata comparison as full file validation.

## 4. Data-quality reporting

Data-quality results should make the following conditions visible:

- Source row count and accepted row count.
- Missing or unparsable timestamps.
- Duplicate asset/timestamp observations.
- Non-numeric and non-finite OHLCV values.
- Invalid OHLC relationships and negative volume.
- Gaps relative to the expected sampling interval.
- Timezone and timestamp-unit assumptions.
- Any excluded or repaired observations and the policy used.

Exclusions and repairs must be explicit, deterministic, and reproducible. Invalid observations must not be silently discarded or changed to make a dataset fit the research pipeline.

## 5. Research integrity requirements

- Preserve raw source files and identify them by checksum.
- Use source-specific adapters to map external formats into the canonical schema.
- Retain source metadata and provenance.
- Do not treat daily bars as interchangeable with intraday bars when constructing intraday realized-volatility targets.
- Do not infer continuous sampling from a dataset's declared frequency; inspect timestamp gaps.
- Keep synthetic test fixtures clearly separated from empirical market data.
- Apply chronological evaluation and ensure that features and estimates use only information available at the forecast origin.

The data contract is a research-integrity boundary: it makes data transformations traceable and helps prevent ingestion assumptions from becoming hidden modeling assumptions.
