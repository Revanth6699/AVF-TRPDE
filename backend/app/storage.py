from __future__ import annotations

import json
import os
import requests
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

import duckdb


class StorageError(RuntimeError):
    """Base exception for AVF-TRPDE persistent storage errors."""


class RecordExistsError(StorageError):
    """Raised when a persistent record already exists."""


class RecordNotFoundError(StorageError):
    """Raised when a persistent record does not exist."""


class DuckDBStorage:
    """
    Central persistent storage layer for AVF-TRPDE.

    The storage layer owns persistence only. It does not contain
    forecasting, risk, portfolio, or research logic.
    """

    _write_lock = RLock()

    def __init__(
        self,
        database_path: str | Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]

        if database_path is None:
            database_path = (
                project_root
                / "storage"
                / "duckdb"
                / "avf_trpde.duckdb"
            )

        self.database_path = Path(database_path)

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.initialize()

    # ------------------------------------------------------------------
    # Connection / initialization
    # ------------------------------------------------------------------

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(
            str(self.database_path),
        )

    def initialize(self) -> None:
        """Create persistent tables when they do not already exist."""

        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS datasets (
                        name VARCHAR PRIMARY KEY,
                        source VARCHAR NOT NULL,
                        frequency VARCHAR NOT NULL,
                        assets VARCHAR NOT NULL,
                        start_timestamp VARCHAR NOT NULL,
                        end_timestamp VARCHAR NOT NULL,
                        row_count BIGINT NOT NULL,
                        fingerprint VARCHAR NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiments (
                        name VARCHAR PRIMARY KEY,
                        description VARCHAR NOT NULL,
                        models VARCHAR NOT NULL,
                        metrics VARCHAR NOT NULL,
                        risk_measures VARCHAR NOT NULL,
                        parameters VARCHAR NOT NULL,
                        metadata VARCHAR NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL
                    )
                    """
                )

                connection.execute(
                    """
                    ALTER TABLE experiments
                    ADD COLUMN IF NOT EXISTS execution_result VARCHAR DEFAULT '{}'
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS forecasts (
                        experiment_name VARCHAR NOT NULL,
                        dataset_name VARCHAR NOT NULL,
                        model VARCHAR NOT NULL,
                        forecasts VARCHAR NOT NULL,
                        observation_count BIGINT NOT NULL,
                        asset_count BIGINT NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL,
                        PRIMARY KEY (experiment_name, model)
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS risk_results (
                        experiment_name VARCHAR NOT NULL,
                        dataset_name VARCHAR NOT NULL,
                        model VARCHAR NOT NULL,
                        risk_points VARCHAR NOT NULL,
                        observation_count BIGINT NOT NULL,
                        asset_count BIGINT NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL,
                        PRIMARY KEY (experiment_name, model)
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS portfolio_results (
                        experiment_name VARCHAR NOT NULL,
                        dataset_name VARCHAR NOT NULL,
                        strategy VARCHAR NOT NULL,
                        positions VARCHAR NOT NULL,
                        observation_count BIGINT NOT NULL,
                        asset_count BIGINT NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL,
                        PRIMARY KEY (experiment_name, strategy)
                    )
                    """
                )

                connection.execute(
                    """
                    ALTER TABLE portfolio_results
                    ADD COLUMN IF NOT EXISTS return_series VARCHAR DEFAULT '[]'
                    """
                )
                connection.execute(
                    """
                    ALTER TABLE portfolio_results
                    ADD COLUMN IF NOT EXISTS performance VARCHAR DEFAULT '{}'
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS portfolio_runs (
                        run_id VARCHAR PRIMARY KEY,
                        experiment_name VARCHAR NOT NULL,
                        strategy VARCHAR NOT NULL,
                        record VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS stress_results (
                        experiment_name VARCHAR NOT NULL,
                        strategy VARCHAR NOT NULL,
                        results VARCHAR NOT NULL,
                        summary VARCHAR NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL,
                        PRIMARY KEY (experiment_name, strategy)
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS reports (
                        experiment_name VARCHAR NOT NULL,
                        dataset_name VARCHAR NOT NULL,
                        report_type VARCHAR NOT NULL,
                        generated_at VARCHAR NOT NULL,
                        sections VARCHAR NOT NULL,
                        status VARCHAR NOT NULL,
                        created_at VARCHAR NOT NULL,
                        PRIMARY KEY (
                            experiment_name,
                            report_type
                        )
                    )
                    """
                )

            finally:
                connection.close()

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _json_dump(value: Any) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    @staticmethod
    def _json_load(value: str) -> Any:
        return json.loads(value)

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def upload_experiment_artifact(self, experiment_name: str, filename: str, payload: bytes) -> str | None:
        """No-op for local-only DuckDB storage; Supabase storage overrides this."""
        return None

    def download_experiment_artifact(self, experiment_name: str, filename: str) -> bytes:
        raise RecordNotFoundError("Experiment artifact is not available in local-only storage.")

    # ------------------------------------------------------------------
    # Dataset persistence
    # ------------------------------------------------------------------

    def save_dataset(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    INSERT INTO datasets (
                        name,
                        source,
                        frequency,
                        assets,
                        start_timestamp,
                        end_timestamp,
                        row_count,
                        fingerprint,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["name"],
                        record["source"],
                        record["frequency"],
                        self._json_dump(record["assets"]),
                        str(record["start_timestamp"]),
                        str(record["end_timestamp"]),
                        record["row_count"],
                        record["fingerprint"],
                        record.get("status", "registered"),
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    f"Dataset '{record['name']}' already exists."
                ) from exc
            finally:
                connection.close()

    def get_dataset(
        self,
        name: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT
                    name,
                    source,
                    frequency,
                    assets,
                    start_timestamp,
                    end_timestamp,
                    row_count,
                    fingerprint,
                    status
                FROM datasets
                WHERE name = ?
                """,
                [name],
            ).fetchone()

            if row is None:
                return None

            return {
                "name": row[0],
                "source": row[1],
                "frequency": row[2],
                "assets": self._json_load(row[3]),
                "start_timestamp": row[4],
                "end_timestamp": row[5],
                "row_count": row[6],
                "fingerprint": row[7],
                "status": row[8],
            }
        finally:
            connection.close()

    def list_datasets(self) -> list[dict[str, Any]]:
        connection = self._connect()

        try:
            rows = connection.execute(
                """
                SELECT
                    name,
                    source,
                    frequency,
                    assets,
                    start_timestamp,
                    end_timestamp,
                    row_count,
                    fingerprint,
                    status
                FROM datasets
                ORDER BY created_at
                """
            ).fetchall()

            return [
                {
                    "name": row[0],
                    "source": row[1],
                    "frequency": row[2],
                    "assets": self._json_load(row[3]),
                    "start_timestamp": row[4],
                    "end_timestamp": row[5],
                    "row_count": row[6],
                    "fingerprint": row[7],
                    "status": row[8],
                }
                for row in rows
            ]
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Experiment persistence
    # ------------------------------------------------------------------

    def save_experiment(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    INSERT INTO experiments (
                        name,
                        description,
                        models,
                        metrics,
                        risk_measures,
                        parameters,
                        metadata,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["name"],
                        record.get("description", ""),
                        self._json_dump(record["models"]),
                        self._json_dump(record["metrics"]),
                        self._json_dump(
                            record.get("risk_measures", [])
                        ),
                        self._json_dump(
                            record.get("parameters", {})
                        ),
                        self._json_dump(
                            record.get("metadata", {})
                        ),
                        record.get("status", "configured"),
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    f"Experiment '{record['name']}' already exists."
                ) from exc
            finally:
                connection.close()

    def get_experiment(
        self,
        name: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT
                    name,
                    description,
                    models,
                    metrics,
                    risk_measures,
                    parameters,
                    metadata,
                    status,
                    execution_result
                FROM experiments
                WHERE name = ?
                """,
                [name],
            ).fetchone()

            if row is None:
                return None

            return {
                "name": row[0],
                "description": row[1],
                "models": self._json_load(row[2]),
                "metrics": self._json_load(row[3]),
                "risk_measures": self._json_load(row[4]),
                "parameters": self._json_load(row[5]),
                "metadata": self._json_load(row[6]),
                "status": row[7],
                "execution_result": self._json_load(row[8] or "{}"),
            }
        finally:
            connection.close()

    def list_experiments(self) -> list[dict[str, Any]]:
        connection = self._connect()

        try:
            rows = connection.execute(
                """
                SELECT
                    name,
                    description,
                    models,
                    metrics,
                    risk_measures,
                    parameters,
                    metadata,
                    status,
                    execution_result
                FROM experiments
                ORDER BY created_at
                """
            ).fetchall()

            return [
                {
                    "name": row[0],
                    "description": row[1],
                    "models": self._json_load(row[2]),
                    "metrics": self._json_load(row[3]),
                    "risk_measures": self._json_load(row[4]),
                    "parameters": self._json_load(row[5]),
                    "metadata": self._json_load(row[6]),
                    "status": row[7],
                    "execution_result": self._json_load(row[8] or "{}"),
                }
                for row in rows
            ]
        finally:
            connection.close()

    def update_experiment_execution(
        self,
        name: str,
        status: str,
        result: dict[str, Any] | None = None,
    ) -> None:
        """Persist the latest experiment execution status and result."""
        with self._write_lock:
            connection = self._connect()
            try:
                cursor = connection.execute(
                    """
                    UPDATE experiments
                    SET status = ?, execution_result = ?
                    WHERE name = ?
                    """,
                    [
                        status,
                        self._json_dump(result or {}),
                        name,
                    ],
                )
                if cursor.rowcount == 0 and self.get_experiment(name) is None:
                    raise RecordNotFoundError(
                        f"Experiment '{name}' was not found."
                    )
            finally:
                connection.close()

    # ------------------------------------------------------------------
    # Forecast persistence
    # ------------------------------------------------------------------

    def save_forecast(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    INSERT INTO forecasts (
                        experiment_name,
                        dataset_name,
                        model,
                        forecasts,
                        observation_count,
                        asset_count,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["model"],
                        self._json_dump(record["forecasts"]),
                        record["observation_count"],
                        record["asset_count"],
                        record["status"],
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    "Forecast for experiment "
                    f"'{record['experiment_name']}' and model "
                    f"'{record['model']}' already exists."
                ) from exc
            finally:
                connection.close()

    def upsert_forecast(
        self,
        record: dict[str, Any],
    ) -> None:
        """Insert or replace a populated forecast result for an experiment/model."""
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO forecasts (
                        experiment_name,
                        dataset_name,
                        model,
                        forecasts,
                        observation_count,
                        asset_count,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["model"],
                        self._json_dump(record["forecasts"]),
                        record["observation_count"],
                        record["asset_count"],
                        record["status"],
                        self._timestamp(),
                    ],
                )
            finally:
                connection.close()

    def get_forecast(
        self,
        experiment_name: str,
        model: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT
                    experiment_name,
                    dataset_name,
                    model,
                    forecasts,
                    observation_count,
                    asset_count,
                    status
                FROM forecasts
                WHERE experiment_name = ?
                  AND model = ?
                """,
                [experiment_name, model],
            ).fetchone()

            if row is None:
                return None

            return {
                "experiment_name": row[0],
                "dataset_name": row[1],
                "model": row[2],
                "forecasts": self._json_load(row[3]),
                "observation_count": row[4],
                "asset_count": row[5],
                "status": row[6],
            }
        finally:
            connection.close()

    def list_forecasts(
        self,
        experiment_name: str | None = None,
    ) -> list[dict[str, Any]]:
        connection = self._connect()

        try:
            if experiment_name is None:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        model,
                        forecasts,
                        observation_count,
                        asset_count,
                        status
                    FROM forecasts
                    ORDER BY created_at
                    """
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        model,
                        forecasts,
                        observation_count,
                        asset_count,
                        status
                    FROM forecasts
                    WHERE experiment_name = ?
                    ORDER BY created_at
                    """,
                    [experiment_name],
                ).fetchall()

            return [
                {
                    "experiment_name": row[0],
                    "dataset_name": row[1],
                    "model": row[2],
                    "forecasts": self._json_load(row[3]),
                    "observation_count": row[4],
                    "asset_count": row[5],
                    "status": row[6],
                }
                for row in rows
            ]
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Risk persistence
    # ------------------------------------------------------------------

    def save_risk(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    INSERT INTO risk_results (
                        experiment_name,
                        dataset_name,
                        model,
                        risk_points,
                        observation_count,
                        asset_count,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["model"],
                        self._json_dump(record["risk_points"]),
                        record["observation_count"],
                        record["asset_count"],
                        record["status"],
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    "Risk result for experiment "
                    f"'{record['experiment_name']}' and model "
                    f"'{record['model']}' already exists."
                ) from exc
            finally:
                connection.close()

    def upsert_risk(
        self,
        record: dict[str, Any],
    ) -> None:
        """Insert or replace a completed risk result for an experiment/model."""
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO risk_results (
                        experiment_name,
                        dataset_name,
                        model,
                        risk_points,
                        observation_count,
                        asset_count,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["model"],
                        self._json_dump(record["risk_points"]),
                        record["observation_count"],
                        record["asset_count"],
                        record["status"],
                        self._timestamp(),
                    ],
                )
            finally:
                connection.close()

    def get_risk(
        self,
        experiment_name: str,
        model: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT
                    experiment_name,
                    dataset_name,
                    model,
                    risk_points,
                    observation_count,
                    asset_count,
                    status
                FROM risk_results
                WHERE experiment_name = ?
                  AND model = ?
                """,
                [experiment_name, model],
            ).fetchone()

            if row is None:
                return None

            return {
                "experiment_name": row[0],
                "dataset_name": row[1],
                "model": row[2],
                "risk_points": self._json_load(row[3]),
                "observation_count": row[4],
                "asset_count": row[5],
                "status": row[6],
            }
        finally:
            connection.close()

    def list_risks(
        self,
        experiment_name: str | None = None,
    ) -> list[dict[str, Any]]:
        connection = self._connect()

        try:
            if experiment_name is None:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        model,
                        risk_points,
                        observation_count,
                        asset_count,
                        status
                    FROM risk_results
                    ORDER BY created_at
                    """
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        model,
                        risk_points,
                        observation_count,
                        asset_count,
                        status
                    FROM risk_results
                    WHERE experiment_name = ?
                    ORDER BY created_at
                    """,
                    [experiment_name],
                ).fetchall()

            return [
                {
                    "experiment_name": row[0],
                    "dataset_name": row[1],
                    "model": row[2],
                    "risk_points": self._json_load(row[3]),
                    "observation_count": row[4],
                    "asset_count": row[5],
                    "status": row[6],
                }
                for row in rows
            ]
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Portfolio persistence
    # ------------------------------------------------------------------

    def save_portfolio(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT INTO portfolio_results (
                        experiment_name, dataset_name, strategy, positions,
                        observation_count, asset_count, status, created_at,
                        return_series, performance
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["strategy"],
                        self._json_dump(record["positions"]),
                        record["observation_count"],
                        record["asset_count"],
                        record["status"],
                        self._timestamp(),
                        self._json_dump(record.get("return_series", [])),
                        self._json_dump(record.get("performance", {})),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    "Portfolio result for experiment "
                    f"'{record['experiment_name']}' and strategy "
                    f"'{record['strategy']}' already exists."
                ) from exc
            finally:
                connection.close()

    def get_portfolio(
        self,
        experiment_name: str,
        strategy: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT experiment_name, dataset_name, strategy, positions,
                       observation_count, asset_count, status,
                       return_series, performance
                FROM portfolio_results
                WHERE experiment_name = ? AND strategy = ?
                """,
                [experiment_name, strategy],
            ).fetchone()
            if row is None:
                return None
            return {
                "experiment_name": row[0],
                "dataset_name": row[1],
                "strategy": row[2],
                "positions": self._json_load(row[3]),
                "observation_count": row[4],
                "asset_count": row[5],
                "status": row[6],
                "return_series": self._json_load(row[7]),
                "performance": self._json_load(row[8]),
            }
        finally:
            connection.close()

    def list_portfolios(
        self,
        experiment_name: str | None = None,
    ) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            query = """
                SELECT experiment_name, dataset_name, strategy, positions,
                       observation_count, asset_count, status,
                       return_series, performance
                FROM portfolio_results
            """
            parameters: list[Any] = []
            if experiment_name is not None:
                query += " WHERE experiment_name = ?"
                parameters.append(experiment_name)
            query += " ORDER BY created_at"
            rows = connection.execute(query, parameters).fetchall()
            return [
                {
                    "experiment_name": row[0],
                    "dataset_name": row[1],
                    "strategy": row[2],
                    "positions": self._json_load(row[3]),
                    "observation_count": row[4],
                    "asset_count": row[5],
                    "status": row[6],
                    "return_series": self._json_load(row[7]),
                    "performance": self._json_load(row[8]),
                }
                for row in rows
            ]
        finally:
            connection.close()

    def save_portfolio_run(self, record: dict[str, Any]) -> None:
        """Persist an immutable, uniquely identified portfolio execution."""
        run_id = str(record.get("run_id", "")).strip()
        if not run_id:
            raise StorageError("Portfolio run_id is required.")
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    "INSERT INTO portfolio_runs (run_id, experiment_name, strategy, record, created_at) VALUES (?, ?, ?, ?, ?)",
                    [run_id, record["experiment_name"], record["strategy"], self._json_dump(record), record.get("created_at", self._timestamp())],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(f"Portfolio run '{run_id}' already exists.") from exc
            finally:
                connection.close()

    def get_portfolio_run(self, run_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT record FROM portfolio_runs WHERE run_id = ?", [run_id]).fetchone()
            return self._json_load(row[0]) if row else None
        finally:
            connection.close()

    def list_portfolio_runs(self, experiment_name: str | None = None) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            if experiment_name is None:
                rows = connection.execute("SELECT record FROM portfolio_runs ORDER BY created_at DESC").fetchall()
            else:
                rows = connection.execute("SELECT record FROM portfolio_runs WHERE experiment_name = ? ORDER BY created_at DESC", [experiment_name]).fetchall()
            return [self._json_load(row[0]) for row in rows]
        finally:
            connection.close()

    def save_stress_result(self, record: dict[str, Any]) -> None:
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT INTO stress_results (
                        experiment_name, strategy, results, summary, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["strategy"],
                        self._json_dump(record["results"]),
                        self._json_dump(record["summary"]),
                        record.get("status", "completed"),
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    f"Stress result for '{record['experiment_name']}' "
                    f"and strategy '{record['strategy']}' already exists."
                ) from exc
            finally:
                connection.close()

    def upsert_stress_result(self, record: dict[str, Any]) -> None:
        """Replace a strategy's stress snapshot after a successful recomputation."""
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO stress_results (
                        experiment_name, strategy, results, summary, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["strategy"],
                        self._json_dump(record["results"]),
                        self._json_dump(record["summary"]),
                        record.get("status", "completed"),
                        self._timestamp(),
                    ],
                )
            finally:
                connection.close()

    def get_stress_result(
        self, experiment_name: str, strategy: str
    ) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                """
                SELECT experiment_name, strategy, results, summary, status
                FROM stress_results WHERE experiment_name = ? AND strategy = ?
                """,
                [experiment_name, strategy],
            ).fetchone()
            if row is None:
                return None
            return {
                "experiment_name": row[0],
                "strategy": row[1],
                "results": self._json_load(row[2]),
                "summary": self._json_load(row[3]),
                "status": row[4],
            }
        finally:
            connection.close()

    def list_stress_results(
        self, experiment_name: str | None = None
    ) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            query = """
                SELECT experiment_name, strategy, results, summary, status
                FROM stress_results
            """
            parameters: list[Any] = []
            if experiment_name is not None:
                query += " WHERE experiment_name = ?"
                parameters.append(experiment_name)
            query += " ORDER BY created_at"
            rows = connection.execute(query, parameters).fetchall()
            return [
                {
                    "experiment_name": row[0],
                    "strategy": row[1],
                    "results": self._json_load(row[2]),
                    "summary": self._json_load(row[3]),
                    "status": row[4],
                }
                for row in rows
            ]
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Report persistence
    # ------------------------------------------------------------------

    def save_report(
        self,
        record: dict[str, Any],
    ) -> None:
        with self._write_lock:
            connection = self._connect()

            try:
                connection.execute(
                    """
                    INSERT INTO reports (
                        experiment_name,
                        dataset_name,
                        report_type,
                        generated_at,
                        sections,
                        status,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["report_type"],
                        str(record["generated_at"]),
                        self._json_dump(record["sections"]),
                        record["status"],
                        self._timestamp(),
                    ],
                )
            except duckdb.ConstraintException as exc:
                raise RecordExistsError(
                    "Report for experiment "
                    f"'{record['experiment_name']}' and type "
                    f"'{record['report_type']}' already exists."
                ) from exc
            finally:
                connection.close()

    def upsert_report(self, record: dict[str, Any]) -> None:
        with self._write_lock:
            connection = self._connect()
            try:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO reports (
                        experiment_name, dataset_name, report_type,
                        generated_at, sections, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        record["experiment_name"],
                        record["dataset_name"],
                        record["report_type"],
                        str(record["generated_at"]),
                        self._json_dump(record["sections"]),
                        record["status"],
                        self._timestamp(),
                    ],
                )
            finally:
                connection.close()

    def get_report(
        self,
        experiment_name: str,
        report_type: str,
    ) -> dict[str, Any] | None:
        connection = self._connect()

        try:
            row = connection.execute(
                """
                SELECT
                    experiment_name,
                    dataset_name,
                    report_type,
                    generated_at,
                    sections,
                    status
                FROM reports
                WHERE experiment_name = ?
                  AND report_type = ?
                """,
                [experiment_name, report_type],
            ).fetchone()

            if row is None:
                return None

            return {
                "experiment_name": row[0],
                "dataset_name": row[1],
                "report_type": row[2],
                "generated_at": row[3],
                "sections": self._json_load(row[4]),
                "status": row[5],
            }
        finally:
            connection.close()

    def list_reports(
        self,
        experiment_name: str | None = None,
    ) -> list[dict[str, Any]]:
        connection = self._connect()

        try:
            if experiment_name is None:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        report_type,
                        generated_at,
                        sections,
                        status
                    FROM reports
                    ORDER BY created_at
                    """
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT
                        experiment_name,
                        dataset_name,
                        report_type,
                        generated_at,
                        sections,
                        status
                    FROM reports
                    WHERE experiment_name = ?
                    ORDER BY created_at
                    """,
                    [experiment_name],
                ).fetchall()

            return [
                {
                    "experiment_name": row[0],
                    "dataset_name": row[1],
                    "report_type": row[2],
                    "generated_at": row[3],
                    "sections": self._json_load(row[4]),
                    "status": row[5],
                }
                for row in rows
            ]
        finally:
            connection.close()




    def delete_dataset(self, name: str) -> bool:
        con = self._connect()
        try:
            con.execute("DELETE FROM datasets WHERE name = ?", [name])
            return True
        finally:
            con.close()

    def delete_experiment(self, name: str) -> bool:
        con = self._connect()
        try:
            if not con.execute("SELECT 1 FROM experiments WHERE name = ?", [name]).fetchone():
                return False
            for table in ("forecasts", "risk_results", "portfolio_results", "portfolio_runs", "stress_results", "reports"):
                con.execute(f"DELETE FROM {table} WHERE experiment_name = ?", [name])
            con.execute("DELETE FROM experiments WHERE name = ?", [name])
            return True
        finally:
            con.close()

    def delete_portfolio(self, experiment_name: str, strategy: str) -> bool:
        con = self._connect()
        try:
            exists = con.execute("SELECT 1 FROM portfolio_results WHERE experiment_name = ? AND strategy = ?", [experiment_name, strategy]).fetchone()
            if not exists:
                return False
            con.execute("DELETE FROM portfolio_results WHERE experiment_name = ? AND strategy = ?", [experiment_name, strategy])
            con.execute("DELETE FROM stress_results WHERE experiment_name = ? AND strategy = ?", [experiment_name, strategy])
            return True
        finally:
            con.close()

    def delete_portfolio_run(self, run_id: str) -> bool:
        con = self._connect()
        try:
            exists = con.execute("SELECT 1 FROM portfolio_runs WHERE run_id = ?", [run_id]).fetchone()
            if not exists:
                return False
            con.execute("DELETE FROM portfolio_runs WHERE run_id = ?", [run_id])
            return True
        finally:
            con.close()


class SupabaseDuckDBStorage(DuckDBStorage):
    """DuckDB analytics cache backed by Supabase durable metadata and file storage."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self._supabase_url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self._supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if bool(self._supabase_url) != bool(self._supabase_key):
            raise StorageError("Configure both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY; refusing to start with partial persistence.")
        if os.getenv("RENDER", "").lower() == "true" and not (self._supabase_url and self._supabase_key):
            raise StorageError("Supabase persistence is required on Render. Configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY before starting the service.")
        self._supabase_enabled = bool(self._supabase_url and self._supabase_key)
        self._object_paths: dict[str, str] = {}
        super().__init__(database_path)
        if self._supabase_enabled:
            self._restore_remote_records()

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        headers = {"apikey": self._supabase_key, "Authorization": f"Bearer {self._supabase_key}", "Content-Type": "application/json"}
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def _rest(self, method: str, table: str, **kwargs: Any) -> requests.Response:
        if not self._supabase_enabled:
            raise StorageError("Supabase persistence is not configured.")
        response = requests.request(method, f"{self._supabase_url}/rest/v1/{table}",
                                    headers=self._headers(kwargs.pop("prefer", None)), timeout=30, **kwargs)
        if response.status_code >= 400:
            raise StorageError(f"Supabase {table} request failed ({response.status_code}): {response.text[:500]}")
        return response

    def _storage_request(self, method: str, object_path: str, **kwargs: Any) -> requests.Response:
        headers = {"apikey": self._supabase_key, "Authorization": f"Bearer {self._supabase_key}", **kwargs.pop("headers", {})}
        url = f"{self._supabase_url}/storage/v1/object/avf-datasets/{object_path}"
        retryable_statuses = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                response = requests.request(
                    method, url, headers=headers, timeout=60, **kwargs
                )
            except requests.RequestException as exc:
                if attempt + 1 >= max_attempts:
                    raise StorageError(
                        f"Supabase Storage request failed after {max_attempts} attempts: {exc}"
                    ) from exc
                time.sleep(min(0.5 * (2 ** attempt), 4.0))
                continue

            if response.status_code < 400:
                return response

            # Supabase Storage can report a missing object as HTTP 400 while
            # its structured error body identifies the underlying 404/NoSuchKey.
            # Treat a missing checkpoint as a cache miss, not a transient error.
            if method.upper() == "GET":
                missing_object = response.status_code == 404
                if not missing_object:
                    try:
                        error_payload = response.json()
                    except (ValueError, requests.exceptions.JSONDecodeError):
                        error_payload = {}
                    error_code = str(error_payload.get("code", "")).lower()
                    error_message = str(error_payload.get("message", "")).lower()
                    missing_object = (
                        error_code in {"nosuchkey", "not_found", "notfound"}
                        or error_message == "object not found"
                        or str(error_payload.get("statusCode", "")) == "404"
                    )
                if missing_object:
                    raise RecordNotFoundError(
                        f"Supabase Storage object '{object_path}' was not found."
                    )

            if response.status_code not in retryable_statuses or attempt + 1 >= max_attempts:
                raise StorageError(
                    f"Supabase Storage request failed ({response.status_code}): {response.text[:500]}"
                )

            # Artifact writes use x-upsert, so retrying a transient response is
            # idempotent and cannot create duplicate objects.
            time.sleep(min(0.5 * (2 ** attempt), 4.0))

        raise StorageError("Supabase Storage request exhausted its retry budget.")

    def _restore_remote_records(self) -> None:
        datasets = self._rest("GET", "avf_datasets", params={"select": "record,object_path", "order": "created_at.asc"}).json()
        experiments = self._rest("GET", "avf_experiments", params={"select": "record", "order": "created_at.asc"}).json()
        results = self._rest("GET", "avf_results", params={"select": "result_type,record", "order": "created_at.asc"}).json()
        reports = self._rest("GET", "avf_reports", params={"select": "record", "order": "created_at.asc"}).json()
        # Supabase is authoritative. Clear every persisted cache table before restoring it.
        con = self._connect()
        try:
            for table in ("datasets", "experiments", "forecasts", "risk_results", "portfolio_results", "portfolio_runs", "stress_results", "reports"):
                con.execute(f"DELETE FROM {table}")
        finally:
            con.close()
        for item in datasets:
            record = item.get("record") or {}
            if not record:
                continue
            object_path = item.get("object_path") or record.get("object_path")
            if object_path:
                self._object_paths[str(record.get("fingerprint", ""))] = object_path
            try:
                super().save_dataset(record)
            except RecordExistsError:
                con = self._connect()
                try:
                    con.execute("""UPDATE datasets SET source=?,frequency=?,assets=?,start_timestamp=?,end_timestamp=?,row_count=?,fingerprint=?,status=? WHERE name=?""",
                                [record["source"],record["frequency"],self._json_dump(record["assets"]),str(record["start_timestamp"]),str(record["end_timestamp"]),record["row_count"],record["fingerprint"],record.get("status","registered"),record["name"]])
                finally:
                    con.close()
        for item in experiments:
            record = item.get("record") or {}
            if not record:
                continue
            super().save_experiment(record)
        restore_methods = {
            "forecast": super().save_forecast,
            "risk": super().save_risk,
            "portfolio": lambda record: super(SupabaseDuckDBStorage, self).save_portfolio_run(record) if record.get("run_id") else super(SupabaseDuckDBStorage, self).save_portfolio(record),
            "stress": super().save_stress_result,
        }
        for item in results:
            record = item.get("record") or {}
            restore = restore_methods.get(str(item.get("result_type", "")).lower())
            if record and restore:
                restore(record)
        for item in reports:
            record = item.get("record") or {}
            if record:
                super().save_report(record)

    def _persist_result(self, result_type: str, record: dict[str, Any], key: str, *, upsert: bool = False) -> None:
        if not self._supabase_enabled:
            return
        payload = {
            "result_type": result_type,
            "experiment_name": record["experiment_name"],
            "result_key": str(record[key]),
            "record": json.loads(self._json_dump(record)),
        }
        prefer = "resolution=merge-duplicates,return=minimal" if upsert else "resolution=ignore-duplicates,return=representation"
        response = self._rest(
            "POST", "avf_results",
            params={"on_conflict": "result_type,experiment_name,result_key"},
            json=payload,
            prefer=prefer,
        )
        if not upsert and not response.json():
            raise RecordExistsError(
                f"{result_type.title()} result '{record[key]}' already exists for experiment '{record['experiment_name']}'."
            )

    def _persist_report(self, record: dict[str, Any], *, upsert: bool = False) -> None:
        if not self._supabase_enabled:
            return
        prefer = "resolution=merge-duplicates,return=minimal" if upsert else "resolution=ignore-duplicates,return=representation"
        response = self._rest(
            "POST", "avf_reports",
            params={"on_conflict": "experiment_name,report_type"},
            json={
                "experiment_name": record["experiment_name"],
                "report_type": record["report_type"],
                "record": json.loads(self._json_dump(record)),
            },
            prefer=prefer,
        )
        if not upsert and not response.json():
            raise RecordExistsError(
                f"Report '{record['report_type']}' already exists for experiment '{record['experiment_name']}'."
            )

    def save_forecast(self, record: dict[str, Any]) -> None:
        self._persist_result("forecast", record, "model")
        super().save_forecast(record)

    def upsert_forecast(self, record: dict[str, Any]) -> None:
        self._persist_result("forecast", record, "model", upsert=True)
        super().upsert_forecast(record)

    def get_forecast(self, experiment_name: str, model: str) -> dict[str, Any] | None:
        """Read forecast results from Supabase, the durable source of truth."""
        if not self._supabase_enabled:
            return super().get_forecast(experiment_name, model)
        rows = self._rest(
            "GET",
            "avf_results",
            params={
                "select": "record",
                "result_type": "eq.forecast",
                "experiment_name": f"eq.{experiment_name}",
                "result_key": f"eq.{model}",
                "limit": "1",
            },
        ).json()
        if not rows:
            return None
        record = rows[0].get("record")
        return dict(record) if isinstance(record, dict) else None

    def list_forecasts(self, experiment_name: str | None = None) -> list[dict[str, Any]]:
        """List persisted forecasts from Supabase rather than a stale local cache."""
        if not self._supabase_enabled:
            return super().list_forecasts(experiment_name)
        params: dict[str, str] = {
            "select": "record",
            "result_type": "eq.forecast",
            "order": "created_at.asc",
        }
        if experiment_name is not None:
            params["experiment_name"] = f"eq.{experiment_name}"
        rows = self._rest("GET", "avf_results", params=params).json()
        return [
            dict(item["record"])
            for item in rows
            if isinstance(item.get("record"), dict) and item["record"]
        ]

    def get_risk(self, experiment_name: str, model: str) -> dict[str, Any] | None:
        if not self._supabase_enabled:
            return super().get_risk(experiment_name, model)
        rows = self._rest("GET", "avf_results", params={"select": "record", "result_type": "eq.risk", "experiment_name": f"eq.{experiment_name}", "result_key": f"eq.{model}", "limit": "1"}).json()
        record = rows[0].get("record") if rows else None
        return dict(record) if isinstance(record, dict) else None

    def list_risks(self, experiment_name: str | None = None) -> list[dict[str, Any]]:
        if not self._supabase_enabled:
            return super().list_risks(experiment_name)
        params: dict[str, str] = {"select": "record,created_at", "result_type": "eq.risk", "order": "created_at.desc"}
        if experiment_name is not None:
            params["experiment_name"] = f"eq.{experiment_name}"
        rows = self._rest("GET", "avf_results", params=params).json()
        return [{**item["record"], "created_at": item.get("created_at")} for item in rows if isinstance(item.get("record"), dict) and item["record"]]

    def save_risk(self, record: dict[str, Any]) -> None:
        self._persist_result("risk", record, "model")
        super().save_risk(record)

    def upsert_risk(self, record: dict[str, Any]) -> None:
        self._persist_result("risk", record, "model", upsert=True)
        super().upsert_risk(record)

    def save_portfolio(self, record: dict[str, Any]) -> None:
        self._persist_result("portfolio", record, "strategy")
        super().save_portfolio(record)

    def save_portfolio_run(self, record: dict[str, Any]) -> None:
        self._persist_result("portfolio", record, "run_id")
        super().save_portfolio_run(record)

    def save_stress_result(self, record: dict[str, Any]) -> None:
        self._persist_result("stress", record, "strategy")
        super().save_stress_result(record)

    def upsert_stress_result(self, record: dict[str, Any]) -> None:
        self._persist_result("stress", record, "strategy", upsert=True)
        super().upsert_stress_result(record)

    def get_report(self, experiment_name: str, report_type: str) -> dict[str, Any] | None:
        if not self._supabase_enabled:
            return super().get_report(experiment_name, report_type)
        rows = self._rest(
            "GET", "avf_reports",
            params={
                "select": "record",
                "experiment_name": f"eq.{experiment_name}",
                "report_type": f"eq.{report_type}",
                "limit": "1",
            },
        ).json()
        record = rows[0].get("record") if rows else None
        return dict(record) if isinstance(record, dict) else None

    def list_reports(self, experiment_name: str | None = None) -> list[dict[str, Any]]:
        if not self._supabase_enabled:
            return super().list_reports(experiment_name)
        params: dict[str, str] = {"select": "record", "order": "created_at.asc"}
        if experiment_name is not None:
            params["experiment_name"] = f"eq.{experiment_name}"
        rows = self._rest("GET", "avf_reports", params=params).json()
        return [dict(item["record"]) for item in rows if isinstance(item.get("record"), dict) and item["record"]]

    def save_report(self, record: dict[str, Any]) -> None:
        self._persist_report(record)
        super().save_report(record)

    def upsert_report(self, record: dict[str, Any]) -> None:
        self._persist_report(record, upsert=True)
        super().upsert_report(record)

    def upload_experiment_artifact(self, experiment_name: str, filename: str, payload: bytes) -> str | None:
        if not self._supabase_enabled:
            return None
        safe_name = Path(experiment_name).name
        safe_file = Path(filename).name
        if safe_name != experiment_name or safe_file != filename or not safe_name or not safe_file:
            raise StorageError("Invalid experiment artifact path.")
        object_path = f"artifacts/{safe_name}/{safe_file}"
        self._storage_request("POST", object_path, data=payload,
                              headers={"Content-Type": "application/octet-stream", "x-upsert": "true"})
        return object_path

    def download_experiment_artifact(self, experiment_name: str, filename: str) -> bytes:
        if not self._supabase_enabled:
            raise RecordNotFoundError("Supabase artifact storage is not configured.")
        safe_name = Path(experiment_name).name
        safe_file = Path(filename).name
        if safe_name != experiment_name or safe_file != filename or not safe_name or not safe_file:
            raise StorageError("Invalid experiment artifact path.")
        response = self._storage_request("GET", f"artifacts/{safe_name}/{safe_file}")
        return response.content

    def upload_dataset_file(self, fingerprint: str, suffix: str, payload: bytes) -> str | None:
        if not self._supabase_enabled:
            return None
        object_path = f"datasets/{fingerprint}{suffix}"
        self._storage_request("POST", object_path, data=payload,
                              headers={"Content-Type": "application/octet-stream", "x-upsert": "true"})
        self._object_paths[fingerprint] = object_path
        return object_path

    def materialize_dataset_file(self, fingerprint: str, suffix: str) -> Path:
        target = Path(__file__).resolve().parents[2] / "data" / "uploads" / f"{fingerprint}{suffix}"
        if target.is_file():
            return target
        object_path = self._object_paths.get(fingerprint)
        if not object_path:
            rows = self._rest("GET", "avf_datasets", params={"select":"object_path,record","record->>fingerprint":f"eq.{fingerprint}","limit":"1"}).json()
            if rows:
                object_path = rows[0].get("object_path") or (rows[0].get("record") or {}).get("object_path")
                if object_path:
                    self._object_paths[fingerprint] = object_path
        if not object_path:
            raise RecordNotFoundError(f"Dataset file {fingerprint}{suffix} is not present in Supabase Storage.")
        response = self._storage_request("GET", object_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
        return target

    def save_dataset(self, record: dict[str, Any]) -> None:
        if self._supabase_enabled:
            remote = dict(record)
            object_path = remote.get("object_path") or self._object_paths.get(str(remote.get("fingerprint","")))
            if object_path:
                remote["object_path"] = object_path
            response = self._rest("POST","avf_datasets",params={"on_conflict":"name"},
                                  json={"name":record["name"],"record":json.loads(self._json_dump(remote)),"object_path":object_path},
                                  prefer="resolution=ignore-duplicates,return=representation")
            if not response.json():
                raise RecordExistsError(f"Dataset '{record['name']}' already exists.")
            if object_path:
                self._object_paths[str(record.get("fingerprint",""))] = object_path
        existing = super().get_dataset(record["name"])
        if existing is None:
            super().save_dataset(record)
        else:
            con = self._connect()
            try:
                con.execute("""UPDATE datasets SET source=?,frequency=?,assets=?,start_timestamp=?,end_timestamp=?,row_count=?,fingerprint=?,status=? WHERE name=?""",
                            [record["source"],record["frequency"],self._json_dump(record["assets"]),str(record["start_timestamp"]),str(record["end_timestamp"]),record["row_count"],record["fingerprint"],record.get("status","registered"),record["name"]])
            finally:
                con.close()

    def get_dataset(self, name: str) -> dict[str, Any] | None:
        """Read dataset metadata from Supabase, the durable source of truth."""
        if self._supabase_enabled:
            rows = self._rest(
                "GET",
                "avf_datasets",
                params={
                    "select": "record,object_path",
                    "name": f"eq.{name}",
                    "limit": "1",
                },
            ).json()
            if not rows:
                return None
            record = dict(rows[0].get("record") or {})
            object_path = rows[0].get("object_path") or record.get("object_path")
            if object_path:
                record["object_path"] = object_path
                fingerprint = str(record.get("fingerprint", ""))
                if fingerprint:
                    self._object_paths[fingerprint] = str(object_path)
            return record

        return super().get_dataset(name)

    def list_datasets(self) -> list[dict[str, Any]]:
        """List datasets from Supabase rather than relying on a process-local cache."""
        if self._supabase_enabled:
            rows = self._rest(
                "GET",
                "avf_datasets",
                params={"select": "record,object_path", "order": "created_at.asc"},
            ).json()
            records: list[dict[str, Any]] = []
            for item in rows:
                record = dict(item.get("record") or {})
                if not record:
                    continue
                object_path = item.get("object_path") or record.get("object_path")
                if object_path:
                    record["object_path"] = object_path
                    fingerprint = str(record.get("fingerprint", ""))
                    if fingerprint:
                        self._object_paths[fingerprint] = str(object_path)
                records.append(record)
            return records

        return super().list_datasets()

    def save_experiment(self, record: dict[str, Any]) -> None:
        if self._supabase_enabled:
            response = self._rest("POST","avf_experiments",params={"on_conflict":"name"},
                                  json={"name":record["name"],"record":json.loads(self._json_dump(record))},
                                  prefer="resolution=ignore-duplicates,return=representation")
            if not response.json():
                raise RecordExistsError(f"Experiment '{record['name']}' already exists.")
        existing = super().get_experiment(record["name"])
        if existing is None:
            super().save_experiment(record)
        else:
            con = self._connect()
            try:
                con.execute("""UPDATE experiments SET description=?,models=?,metrics=?,risk_measures=?,parameters=?,metadata=?,status=?,execution_result=? WHERE name=?""",
                            [record.get("description",""),self._json_dump(record.get("models",[])),self._json_dump(record.get("metrics",[])),self._json_dump(record.get("risk_measures",[])),self._json_dump(record.get("parameters",{})),self._json_dump(record.get("metadata",{})),record.get("status","configured"),self._json_dump(record.get("execution_result",{})),record["name"]])
            finally:
                con.close()

    def get_experiment(self, name: str) -> dict[str, Any] | None:
        """Read experiment state from Supabase, the durable source of truth."""
        if not self._supabase_enabled:
            return super().get_experiment(name)
        rows = self._rest(
            "GET",
            "avf_experiments",
            params={"select": "record", "name": f"eq.{name}", "limit": "1"},
        ).json()
        if not rows:
            return None
        record = rows[0].get("record")
        return dict(record) if isinstance(record, dict) else None

    def list_experiments(self) -> list[dict[str, Any]]:
        """List experiments from Supabase, never a stale process-local cache."""
        if not self._supabase_enabled:
            return super().list_experiments()
        rows = self._rest(
            "GET",
            "avf_experiments",
            params={"select": "record", "order": "created_at.asc"},
        ).json()
        return [
            dict(item["record"])
            for item in rows
            if isinstance(item.get("record"), dict) and item["record"]
        ]

    def delete_dataset(self, name: str) -> bool:
        record = self.get_dataset(name)
        if record is None:
            return False
        fingerprint = str(record.get("fingerprint", ""))
        object_path = record.get("object_path") or self._object_paths.get(fingerprint)
        if self._supabase_enabled:
            self._rest("DELETE", "avf_datasets", params={"name": f"eq.{name}"}, prefer="return=minimal")
            if object_path:
                remaining = self._rest("GET", "avf_datasets", params={"select":"name", "object_path":f"eq.{object_path}", "limit":"1"}).json()
                if not remaining:
                    self._storage_request("DELETE", str(object_path))
            self._object_paths.pop(fingerprint, None)
        root = Path(__file__).resolve().parents[2] / "data"
        still_referenced = False
        if self._supabase_enabled and object_path:
            still_referenced = bool(self._rest("GET", "avf_datasets", params={"select":"name", "object_path":f"eq.{object_path}", "limit":"1"}).json())
        if not still_referenced:
            for folder, suffix in (("uploads", ".csv"), ("uploads", ".parquet"), ("raw", ".source.csv"), ("raw", ".metadata.json")):
                path = root / folder / f"{fingerprint}{suffix}"
                if path.exists():
                    path.unlink()
        return super().delete_dataset(name)

    def delete_experiment(self, name: str) -> bool:
        if self.get_experiment(name) is None:
            return False
        if self._supabase_enabled:
            self._rest("DELETE", "avf_jobs", params={"experiment_name": f"eq.{name}"}, prefer="return=minimal")
            self._rest("DELETE", "avf_results", params={"experiment_name": f"eq.{name}"}, prefer="return=minimal")
            self._rest("DELETE", "avf_reports", params={"experiment_name": f"eq.{name}"}, prefer="return=minimal")
            self._rest("DELETE", "avf_experiments", params={"name": f"eq.{name}"}, prefer="return=minimal")
            safe_name = Path(name).name
            if safe_name == name and safe_name:
                listing = requests.post(
                    f"{self._supabase_url}/storage/v1/object/list/avf-datasets",
                    headers=self._headers(),
                    json={"prefix": f"artifacts/{safe_name}", "limit": 1000},
                    timeout=30,
                )
                if listing.status_code < 400:
                    for item in listing.json():
                        if item.get("name"):
                            self._storage_request("DELETE", f"artifacts/{safe_name}/{item['name']}")
        return super().delete_experiment(name)

    def delete_portfolio(self, experiment_name: str, strategy: str) -> bool:
        if self.get_portfolio(experiment_name, strategy) is None:
            return False
        if self._supabase_enabled:
            self._rest("DELETE", "avf_results", params={"result_type":"eq.portfolio", "experiment_name":f"eq.{experiment_name}", "result_key":f"eq.{strategy}"}, prefer="return=minimal")
        return super().delete_portfolio(experiment_name, strategy)

    def delete_portfolio_run(self, run_id: str) -> bool:
        record = self.get_portfolio_run(run_id)
        if record is None:
            return False
        if self._supabase_enabled:
            self._rest("DELETE", "avf_results", params={"result_type":"eq.portfolio", "experiment_name":f"eq.{record['experiment_name']}", "result_key":f"eq.{run_id}"}, prefer="return=minimal")
        return super().delete_portfolio_run(run_id)

    def update_experiment_execution(self, name: str, status: str, result: dict[str, Any] | None = None) -> None:
        if not self._supabase_enabled:
            super().update_experiment_execution(name, status, result)
            return
        record = self.get_experiment(name)
        if record is None:
            raise RecordNotFoundError(f"Experiment '{name}' does not exist.")
        record["status"] = status
        record["execution_result"] = result or {}
        self._rest("POST","avf_experiments",params={"on_conflict":"name"},
                   json={"name":name,"record":json.loads(self._json_dump(record))},
                   prefer="resolution=merge-duplicates,return=minimal")
        super().update_experiment_execution(name,status,result)



storage = SupabaseDuckDBStorage()
