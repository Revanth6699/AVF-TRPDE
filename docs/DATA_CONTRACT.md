# Data contract and ingestion policy

## Canonical observation schema

The current research pipeline uses these required columns:

| Column | Meaning | Rule |
|---|---|---|
| timestamp | Observation time | Parseable timestamp; normalize consistently |
| asset_id | Instrument identifier | Non-empty; normalized to uppercase |
| open | Opening price | Numeric and positive |
| high | High price | Numeric, positive and not below open/close/low |
| low | Low price | Numeric, positive and not above open/close |
| close | Closing price | Numeric and positive |
| volume | Traded volume | Numeric and non-negative |

The pair asset_id + timestamp must be unique. Rows are sorted deterministically before research execution.

## Current supported ingestion

- CSV and Parquet uploads through POST /datasets/upload must already use the canonical column names.
- The current upload API validates the required fields and basic OHLCV integrity.
- Twelve Data loading exists in the backend and requires its provider configuration.
- Daily bars are not a substitute for intraday bars when constructing intraday realized-volatility targets. The current research resolver may require a matching intraday dataset for daily price inputs.

Metadata registration through POST /datasets stores a dataset description. It does not upload a file, download market observations or prove that a data source is accessible.

## Known limitation: raw Binance Vision files

Binance Vision spot kline CSV files are headerless and commonly contain 12 source fields:

1. open time;
2. open;
3. high;
4. low;
5. close;
6. base-asset volume;
7. close time;
8. quote-asset volume;
9. number of trades;
10. taker-buy base-asset volume;
11. taker-buy quote-asset volume;
12. ignore/reserved field.

These files are not accepted directly by the current canonical upload endpoint. Do not edit the original CSV or discard fields manually as a workaround.

## Required adapter behavior

A future Binance Vision adapter must:

1. retain the exact uploaded/downloaded source bytes as an immutable raw artifact;
2. calculate and persist a SHA-256 checksum for the raw artifact;
3. parse the documented 12-column layout without guessing headers;
4. handle timestamp units explicitly (milliseconds versus microseconds) and reject ambiguous values;
5. map open time, OHLC and base-asset volume into the canonical schema;
6. retain close time, quote volume, trade count and taker-buy fields in source metadata or a linked raw/derived artifact;
7. record symbol, market type, interval, retrieval source, retrieval time, source filename and adapter version;
8. validate ordering, duplicates, missing values, price ranges and volume;
9. produce a derived canonical artifact without changing the raw file;
10. provide tests using known source rows and edge cases.

The adapter is a required future implementation item; this document does not claim it is already implemented.

## Data-quality reporting

Ingestion should report, not silently hide:

- source row count and accepted row count;
- missing and unparsable timestamps;
- duplicate asset/timestamp observations;
- non-numeric and non-finite OHLCV values;
- invalid OHLC ranges and negative volume;
- gaps in the expected sampling interval;
- timezone and timestamp-unit assumptions.

Any exclusion or repair must be explicit, deterministic and reproducible.
