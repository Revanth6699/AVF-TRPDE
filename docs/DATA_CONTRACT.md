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

- Canonical CSV and Parquet uploads through POST /datasets/upload must use the canonical column names.
- Raw Binance Vision spot kline CSV uploads are also supported by selecting source_format=binance_vision_spot_klines and supplying the symbol. The adapter validates the 12-column headerless layout, detects millisecond versus microsecond epoch timestamps by magnitude, and rejects unsupported/ambiguous units.
- For Binance input, the original bytes are stored unchanged under data/raw using their SHA-256 fingerprint. A metadata sidecar records the source filename, symbol, timestamp unit, source columns and adapter version. A separate canonical CSV is stored under data/uploads using the same fingerprint; the research resolver loads this derived artifact.
- The current upload API validates required canonical fields and basic OHLCV integrity.
- Twelve Data loading exists in the backend and requires its provider configuration.
- Daily bars are not a substitute for intraday bars when constructing intraday realized-volatility targets. The current research resolver may require a matching intraday dataset for daily price inputs.

Metadata registration through POST /datasets stores a dataset description. It does not upload a file, download market observations or prove that a data source is accessible. POST /datasets/validate currently compares registered metadata fields; it does not re-read or independently validate the stored file. File-level checks occur during upload and research-time resolution.

## Binance Vision adapter coverage

The current adapter supports Binance Vision spot kline CSV files, which are headerless and commonly contain 12 source fields:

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

Select the Binance Vision spot kline format in the dataset upload interface and provide the instrument symbol. Do not edit the original CSV or discard fields manually as a workaround. The original bytes are preserved; only the derived research artifact is reduced to the seven canonical fields.

The adapter's supported behavior is:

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

Additional Binance formats (for example futures klines or alternate export layouts) are not implied to be supported. Add separate explicit adapters and fixtures before claiming support.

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
