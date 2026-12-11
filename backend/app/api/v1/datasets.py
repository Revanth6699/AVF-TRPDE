from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile, status

from backend.app.data.binance_vision import BinanceVisionAdapterError, parse_binance_vision_klines
from backend.app.data.quality import build_dataset_quality_report
from backend.app.schemas.dataset import (
    DatasetListItem,
    DatasetListResponse,
    DatasetRequest,
    DatasetResponse,
    DatasetValidationRequest,
    DatasetValidationResponse,
)
from backend.app.storage import (
    RecordExistsError,
    storage,
)


MAX_UPLOAD_BYTES = int(os.getenv("MAX_DATASET_UPLOAD_MB", "25")) * 1024 * 1024
MAX_QUALITY_ASSESSMENT_ROWS = 500_000
MAX_QUALITY_ASSESSMENT_BYTES = 50 * 1024 * 1024
DATASET_UPLOAD_TOKEN = os.getenv("DATASET_UPLOAD_TOKEN", "").strip()
UPLOAD_DIR = Path(__file__).resolve().parents[4] / "data" / "uploads"
RAW_UPLOAD_DIR = Path(__file__).resolve().parents[4] / "data" / "raw"
REQUIRED_COLUMNS = {"timestamp", "asset_id", "open", "high", "low", "close", "volume"}


router = APIRouter(
    prefix="/datasets",
    tags=["datasets"],
)

@router.post(
    "/upload",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    name: str = Form(..., min_length=1, max_length=120),
    frequency: str = Form(..., min_length=1, max_length=40),
    file: UploadFile = File(...),
    source_format: str = Form(default="canonical"),
    symbol: str | None = Form(default=None),
    x_dataset_upload_token: str | None = Header(default=None),
) -> DatasetResponse:
    """Upload canonical OHLCV data or adapt a raw Binance Vision spot kline CSV."""
    if not DATASET_UPLOAD_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset uploads are disabled until DATASET_UPLOAD_TOKEN is configured.",
        )
    if not x_dataset_upload_token or not hmac.compare_digest(
        x_dataset_upload_token, DATASET_UPLOAD_TOKEN
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid dataset upload token is required.",
        )
    filename = (file.filename or "").lower()
    suffix = Path(filename).suffix
    if suffix not in {".csv", ".parquet", ".pq"}:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only CSV and Parquet files are supported.",
        )

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {limit_mb} MB upload limit.",
        )

    if source_format not in {"canonical", "binance_vision_spot_klines"}:
        raise HTTPException(status_code=422, detail="source_format must be canonical or binance_vision_spot_klines.")
    if source_format == "binance_vision_spot_klines":
        if suffix != ".csv":
            raise HTTPException(status_code=415, detail="Binance Vision kline input must be a CSV file.")
        try:
            dataframe, source_metadata = parse_binance_vision_klines(payload, symbol or "")
        except BinanceVisionAdapterError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        try:
            dataframe = (
                pd.read_csv(io.BytesIO(payload))
                if suffix == ".csv"
                else pd.read_parquet(io.BytesIO(payload))
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Unable to read the uploaded {suffix[1:].upper()} file: {exc}",
            ) from exc
        source_metadata = None

    missing = sorted(REQUIRED_COLUMNS.difference(dataframe.columns))
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"message": "Dataset is missing required columns.", "missing_columns": missing},
        )
    if dataframe.empty:
        raise HTTPException(status_code=422, detail="Dataset contains no data rows.")

    dataframe = dataframe.copy()
    dataframe["timestamp"] = pd.to_datetime(dataframe["timestamp"], errors="coerce", utc=True)
    dataframe["asset_id"] = dataframe["asset_id"].astype("string").str.strip().str.upper()
    numeric_columns = ["open", "high", "low", "close", "volume"]
    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors="coerce")

    invalid = dataframe["timestamp"].isna() | dataframe["asset_id"].isna() | dataframe["asset_id"].eq("")
    invalid |= dataframe[numeric_columns].isna().any(axis=1)
    invalid |= ~np.isfinite(dataframe[numeric_columns].to_numpy(dtype=float)).all(axis=1)
    if invalid.any():
        raise HTTPException(
            status_code=422,
            detail=f"Dataset contains {int(invalid.sum())} invalid row(s). Check timestamps, asset_id and OHLCV values.",
        )

    price_columns = ["open", "high", "low", "close"]
    invalid_prices = (dataframe[price_columns] <= 0).any(axis=1)
    invalid_prices |= dataframe["high"] < dataframe[["open", "close", "low"]].max(axis=1)
    invalid_prices |= dataframe["low"] > dataframe[["open", "close"]].min(axis=1)
    invalid_prices |= dataframe["volume"] < 0
    if invalid_prices.any():
        raise HTTPException(
            status_code=422,
            detail=f"Dataset contains {int(invalid_prices.sum())} invalid OHLC price-range or negative-volume row(s).",
        )

    if not name.strip():
        raise HTTPException(status_code=422, detail="Dataset name cannot be blank.")
    if dataframe.duplicated(["asset_id", "timestamp"]).any():
        raise HTTPException(
            status_code=422,
            detail="Dataset contains duplicate asset_id/timestamp rows.",
        )

    fingerprint = hashlib.sha256(payload).hexdigest()
    assets = sorted(dataframe["asset_id"].unique().tolist())
    start_timestamp = dataframe["timestamp"].min().to_pydatetime()
    end_timestamp = dataframe["timestamp"].max().to_pydatetime()
    stored_suffix = ".parquet" if source_format == "canonical" and suffix in {".parquet", ".pq"} else ".csv"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored_path = UPLOAD_DIR / f"{fingerprint}{stored_suffix}"
    file_preexisted = stored_path.exists()
    raw_path = None
    metadata_path = None
    if not file_preexisted:
        if source_format == "binance_vision_spot_klines":
            stored_path.write_bytes(dataframe.to_csv(index=False).encode("utf-8"))
            RAW_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            raw_path = RAW_UPLOAD_DIR / f"{fingerprint}.source.csv"
            metadata_path = RAW_UPLOAD_DIR / f"{fingerprint}.metadata.json"
            raw_path.write_bytes(payload)
            sidecar = {
                **(source_metadata or {}),
                "original_filename": file.filename,
                "sha256": fingerprint,
                "source_bytes": len(payload),
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            metadata_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        else:
            stored_path.write_bytes(payload)

    dataset_source = (
        "binance_vision"
        if source_format == "binance_vision_spot_klines"
        else ("parquet" if stored_suffix == ".parquet" else "csv")
    )
    record = {
        "name": name.strip(),
        "source": dataset_source,
        "frequency": frequency.strip(),
        "assets": assets,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "row_count": int(len(dataframe)),
        "fingerprint": fingerprint,
        "status": "registered",
    }
    try:
        object_path = storage.upload_dataset_file(fingerprint, stored_suffix, stored_path.read_bytes())
        if object_path:
            record["object_path"] = object_path
        storage.save_dataset(record)
    except RecordExistsError as exc:
        if not file_preexisted:
            for path in (stored_path, raw_path, metadata_path):
                if path is not None and path.exists():
                    path.unlink()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception:
        if not file_preexisted:
            for path in (stored_path, raw_path, metadata_path):
                if path is not None and path.exists():
                    path.unlink()
        raise

    return _dataset_response(record)


def _validate_date_range(
    start_timestamp,
    end_timestamp,
) -> None:
    """Validate dataset time boundaries."""

    if start_timestamp > end_timestamp:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "start_timestamp must be earlier than or equal "
                "to end_timestamp."
            ),
        )


def _dataset_response(
    record: dict,
) -> DatasetResponse:
    """Convert a persistent dataset record to the API response."""

    return DatasetResponse(
        name=record["name"],
        source=record["source"],
        frequency=record["frequency"],
        assets=record["assets"],
        start_timestamp=record["start_timestamp"],
        end_timestamp=record["end_timestamp"],
        row_count=record["row_count"],
        fingerprint=record["fingerprint"],
        status=record["status"],
    )


@router.post(
    "",
    response_model=DatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_dataset(
    request: DatasetRequest,
) -> DatasetResponse:
    """Register and persist a dataset definition."""

    _validate_date_range(
        request.start_timestamp,
        request.end_timestamp,
    )

    record = {
        "name": request.name,
        "source": request.source,
        "frequency": request.frequency,
        "assets": request.assets,
        "start_timestamp": request.start_timestamp,
        "end_timestamp": request.end_timestamp,
        "row_count": request.row_count,
        "fingerprint": request.fingerprint,
        "status": "registered",
    }

    try:
        storage.save_dataset(record)
    except RecordExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return _dataset_response(record)


@router.post(
    "/validate",
    response_model=DatasetValidationResponse,
)
def validate_dataset(
    request: DatasetValidationRequest,
) -> DatasetValidationResponse:
    """
    Validate a persisted dataset definition.

    The API validates registration metadata here. It does not
    fabricate data-level validation results when no dataset
    storage/loader has been connected.
    """

    registered = storage.get_dataset(request.name)

    if registered is None:
        return DatasetValidationResponse(
            valid=False,
            row_count=0,
            asset_count=len(request.assets),
            start_timestamp=None,
            end_timestamp=None,
            assets=request.assets,
            errors=[
                f"Dataset '{request.name}' is not registered."
            ],
            warnings=[],
        )

    errors: list[str] = []
    warnings: list[str] = []

    if registered["source"] != request.source:
        errors.append(
            "Requested source does not match the registered dataset."
        )

    if registered["frequency"] != request.frequency:
        errors.append(
            "Requested frequency does not match the registered dataset."
        )

    if registered["assets"] != request.assets:
        errors.append(
            "Requested assets do not match the registered dataset."
        )

    return DatasetValidationResponse(
        valid=not errors,
        row_count=registered["row_count"],
        asset_count=len(registered["assets"]),
        start_timestamp=registered["start_timestamp"],
        end_timestamp=registered["end_timestamp"],
        assets=registered["assets"],
        errors=errors,
        warnings=warnings,
    )


@router.get(
    "/{dataset_name}/quality",
)
def get_dataset_quality_report(dataset_name: str) -> dict:
    """Analyze the persisted canonical OHLCV file; never mutate stored data."""
    record = storage.get_dataset(dataset_name)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' was not found.")

    fingerprint = str(record.get("fingerprint", ""))
    suffix = ".parquet" if str(record.get("source", "")).lower() == "parquet" else ".csv"
    try:
        materialize = getattr(storage, "materialize_dataset_file", None)
        path = materialize(fingerprint, suffix) if callable(materialize) else UPLOAD_DIR / f"{fingerprint}{suffix}"
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError("Persisted dataset file is unavailable.")
        if path.stat().st_size > MAX_QUALITY_ASSESSMENT_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Dataset is too large for on-demand quality assessment on this service tier.",
            )
        if suffix == ".parquet":
            parquet_rows = pq.ParquetFile(path).metadata.num_rows
            if parquet_rows > MAX_QUALITY_ASSESSMENT_ROWS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Quality assessment is limited to {MAX_QUALITY_ASSESSMENT_ROWS:,} rows per request.",
                )
            dataframe = pd.read_parquet(path)
        else:
            dataframe = pd.read_csv(path, nrows=MAX_QUALITY_ASSESSMENT_ROWS + 1)
            if len(dataframe) > MAX_QUALITY_ASSESSMENT_ROWS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Quality assessment is limited to {MAX_QUALITY_ASSESSMENT_ROWS:,} rows per request.",
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to load the persisted dataset for quality assessment: {exc}",
        ) from exc

    report = build_dataset_quality_report(dataframe, str(record.get("frequency", "unknown")))
    report.update({
        "dataset_name": record["name"],
        "fingerprint": fingerprint,
        "source": record.get("source"),
        "assessed_at": datetime.now(timezone.utc).isoformat(),
    })
    return report


@router.get(
    "",
    response_model=DatasetListResponse,
)
def list_datasets() -> DatasetListResponse:
    """List persistently registered datasets."""

    records = storage.list_datasets()

    datasets = [
        DatasetListItem(
            name=record["name"],
            source=record["source"],
            frequency=record["frequency"],
            asset_count=len(record["assets"]),
            assets=record["assets"],
            row_count=record["row_count"],
            start_timestamp=record["start_timestamp"],
            end_timestamp=record["end_timestamp"],
            fingerprint=record["fingerprint"],
        )
        for record in records
    ]

    return DatasetListResponse(
        datasets=datasets,
        count=len(datasets),
    )

@router.delete("/{dataset_name}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_name: str) -> None:
    """Delete a dataset registration and its stored file when it is no longer shared."""
    record = storage.get_dataset(dataset_name)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset was not found.")
    linked = [
        item["name"] for item in storage.list_experiments()
        if item.get("parameters", {}).get("dataset_name") == dataset_name
        or item.get("execution_result", {}).get("dataset_name") == dataset_name
    ]
    if linked:
        raise HTTPException(
            status_code=409,
            detail={"message": "Delete the linked experiments first.", "experiments": linked},
        )
    storage.delete_dataset(dataset_name)
