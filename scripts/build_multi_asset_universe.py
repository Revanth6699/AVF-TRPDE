from __future__ import annotations

import argparse
import calendar
from datetime import date, datetime, timezone
from io import BytesIO
from pathlib import Path
import sys
import time
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.data.binance_vision import (
    BinanceVisionAdapterError,
    parse_binance_vision_klines,
)
from backend.app.data.multi_asset_universe import (
    DEFAULT_UNIVERSE,
    MultiAssetUniverseError,
    build_synchronized_hourly_universe,
)


BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
USER_AGENT = "AVF-TRPDE-multi-asset-research/1.0"


def month_starts(start: date, end: date):
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield date(year, month, 1)
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1


def download_symbol(symbol: str, start: date, end: date) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    for month in month_starts(start, end):
        filename = f"{symbol}-1h-{month:%Y-%m}.zip"
        url = f"{BASE_URL}/{symbol}/1h/{filename}"
        response = session.get(url, timeout=(15, 90))
        if response.status_code == 404:
            raise RuntimeError(
                f"Binance archive not found: {url}. Do not silently omit a month or asset."
            )
        response.raise_for_status()
        try:
            with ZipFile(BytesIO(response.content)) as archive:
                csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
                if len(csv_names) != 1:
                    raise RuntimeError(f"Expected one CSV in {filename}; found {len(csv_names)}.")
                payload = archive.read(csv_names[0])
        except BadZipFile as exc:
            raise RuntimeError(f"Invalid ZIP archive returned for {url}.") from exc
        frame, _ = parse_binance_vision_klines(payload, symbol)
        frames.append(frame)
        print(f"{symbol}: downloaded {month:%Y-%m} ({len(frame):,} rows)")
        time.sleep(0.15)
    if not frames:
        raise RuntimeError(f"No monthly data was downloaded for {symbol}.")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.loc[
        combined["timestamp"].between(
            pd.Timestamp(start, tz="UTC"),
            pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1),
        )
    ]
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and validate a synchronized Binance Spot 1-hour multi-asset universe."
    )
    parser.add_argument("--start", default="2023-01-01", help="UTC start date (inclusive), YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="UTC end date (inclusive); defaults to the last completed month.")
    parser.add_argument("--output", default="data/processed/binance_spot_1h_multi_asset.parquet")
    parser.add_argument("--minimum-history-days", type=int, default=1095)
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    if args.end:
        end = date.fromisoformat(args.end)
    else:
        today = datetime.now(timezone.utc).date()
        last_day = today.replace(day=1)
        end = date.fromordinal(last_day.toordinal() - 1)
    if start > end:
        parser.error("--start must be on or before --end")

    print(f"Universe: {', '.join(DEFAULT_UNIVERSE)}")
    print(f"UTC range: {start.isoformat()} through {end.isoformat()}")
    frames = [download_symbol(symbol, start, end) for symbol in DEFAULT_UNIVERSE]
    combined = pd.concat(frames, ignore_index=True)

    try:
        universe = build_synchronized_hourly_universe(
            combined,
            symbols=DEFAULT_UNIVERSE,
            minimum_history_days=args.minimum_history_days,
        )
    except MultiAssetUniverseError as exc:
        raise SystemExit(f"UNIVERSE VALIDATION FAILED: {exc}") from exc

    output = (PROJECT_ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    universe.dataframe.to_parquet(output, index=False)
    print("\nMULTI-ASSET UNIVERSE VALIDATED")
    print(f"Assets: {', '.join(universe.assets)}")
    print(f"Common UTC range: {universe.start_timestamp} -> {universe.end_timestamp}")
    print(f"Rows per asset: {universe.rows_per_asset:,}")
    print(f"Total rows: {len(universe.dataframe):,}")
    print(f"Parquet: {output}")
    print("No missing bars were filled or imputed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
