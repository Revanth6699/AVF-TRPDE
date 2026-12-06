from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Any

from backend.app.api.v1.experiments import (
    _execute_research,
    _registered_experiment_config,
)
from backend.app.experiments.configuration import parse_experiment_config
from backend.app.experiments.cancellation import ExperimentCancelled
from backend.app.experiments.durable_queue import (
    claim_job,
    finish_job,
    get_job,
    heartbeat,
)
from backend.app.storage import storage

logger = logging.getLogger("avf.worker")
logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
LEASE_SECONDS = int(os.getenv("AVF_WORKER_LEASE_SECONDS", "180"))
HEARTBEAT_SECONDS = max(10, min(60, LEASE_SECONDS // 3))
WORKER_ID = os.getenv("AVF_WORKER_ID") or f"{socket.gethostname()}-{os.getpid()}"


def _execute(job: dict[str, Any]) -> None:
    job_id = str(job["id"])
    name = str(job["experiment_name"])
    lease_lost = threading.Event()
    stop_heartbeat = threading.Event()

    def heartbeat_loop() -> None:
        while not stop_heartbeat.wait(HEARTBEAT_SECONDS):
            try:
                if not heartbeat(job_id, WORKER_ID, LEASE_SECONDS):
                    lease_lost.set()
                    return
            except Exception:
                logger.exception("Heartbeat failed for job %s", job_id)
                lease_lost.set()
                return

    thread = threading.Thread(
        target=heartbeat_loop,
        name=f"avf-heartbeat-{job_id[:8]}",
        daemon=True,
    )
    thread.start()

    last_status_poll = [-5.0]
    cached_cancel = [False]

    def cancel_check() -> bool:
        if lease_lost.is_set():
            return True
        # Walk-forward calls this at fold boundaries. Poll Supabase at a
        # bounded interval rather than issuing one HTTP request per fold.
        now = time.monotonic()
        if now - last_status_poll[0] < 5:
            return cached_cancel[0]
        last_status_poll[0] = now
        try:
            current = get_job(job_id)
        except Exception:
            logger.exception("Unable to verify lease for job %s", job_id)
            lease_lost.set()
            return True
        if current is None or current.get("worker_id") != WORKER_ID:
            lease_lost.set()
            return True
        cached_cancel[0] = current.get("status") != "running"
        return cached_cancel[0]

    try:
        logger.info("Starting durable experiment job %s for %s on worker %s", job_id, name, WORKER_ID)
        record = storage.get_experiment(name)
        if record is None:
            raise RuntimeError(f"Experiment '{name}' no longer exists.")
        config = parse_experiment_config(_registered_experiment_config(record))
        if len(config.experiments) != 1:
            raise RuntimeError("Expected exactly one registered experiment per durable job.")
        experiment = config.experiments[0]
        logger.info("Loaded experiment configuration for job %s; requested models=%s", job_id, experiment.models)
        result = _execute_research(experiment, record, cancel_check)
        if cancel_check():
            raise ExperimentCancelled("Experiment cancelled or worker lease lost.")
        logger.info("Research pipeline finished for job %s; persisting final result", job_id)
        storage.update_experiment_execution(name, "completed", result)
        if not finish_job(job_id, WORKER_ID, "completed"):
            logger.error("Job %s completed but its lease was no longer owned.", job_id)
        else:
            logger.info("Durable experiment job %s completed successfully", job_id)
    except ExperimentCancelled as exc:
        if lease_lost.is_set():
            logger.warning("Job %s lost its lease; leaving status to the current owner.", job_id)
        else:
            storage.update_experiment_execution(name, "cancelled", {"message": str(exc)})
            finish_job(job_id, WORKER_ID, "cancelled", str(exc))
    except Exception as exc:
        logger.exception("Experiment job %s failed: %s", job_id, exc)
        if lease_lost.is_set():
            logger.warning("Job %s lost its lease during failure handling; not overwriting current owner.", job_id)
        else:
            storage.update_experiment_execution(name, "failed", {"error": str(exc)})
            finish_job(job_id, WORKER_ID, "failed", str(exc)[:2000])
    finally:
        stop_heartbeat.set()
        thread.join(timeout=2)


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    idle_seconds = max(5, int(os.getenv("AVF_WORKER_IDLE_SECONDS", "20")))
    max_jobs = max(1, int(os.getenv("AVF_WORKER_MAX_JOBS", "1")))
    processed = 0

    while processed < max_jobs:
        job = claim_job(WORKER_ID, LEASE_SECONDS)
        if job is None:
            break
        logger.info(
            "Claimed durable experiment job %s for %s (attempt %s)",
            job["id"], job["experiment_name"], job.get("attempts"),
        )
        _execute(job)
        processed += 1

    if processed == 0:
        logger.info("No queued experiment jobs.")
        time.sleep(idle_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



_background_thread: threading.Thread | None = None
_background_stop: threading.Event | None = None


def run_forever(stop_event: threading.Event) -> None:
    """Continuously drain the durable queue inside the Render API process.

    Queue claiming is atomic in Supabase, so multiple app instances may run
    this loop without claiming the same job. Each process executes one job
    at a time and keeps the API process alive while long research runs.
    """
    idle_seconds = max(5, int(os.getenv("AVF_WORKER_IDLE_SECONDS", "10")))
    retry_seconds = max(5, int(os.getenv("AVF_WORKER_RETRY_SECONDS", "15")))
    while not stop_event.is_set():
        try:
            job = claim_job(WORKER_ID, LEASE_SECONDS)
            if job is None:
                stop_event.wait(idle_seconds)
                continue
            logger.info(
                "Claimed durable experiment job %s for %s (attempt %s)",
                job["id"], job["experiment_name"], job.get("attempts"),
            )
            _execute(job)
        except Exception:
            logger.exception("Durable worker loop failed; retrying without stopping the API.")
            stop_event.wait(retry_seconds)


def start_background_worker() -> bool:
    """Start one queue-draining thread when durable persistence is configured."""
    global _background_thread, _background_stop
    # Production queue execution is handled by the independent scheduled
    # GitHub Actions worker. Do not consume the constrained Render API
    # process for long-running model fitting unless explicitly opted in.
    enabled = os.getenv("AVF_INLINE_WORKER_ENABLED", "false").strip().lower()
    if enabled in {"0", "false", "no", "off"}:
        logger.info("Inline durable worker disabled by AVF_INLINE_WORKER_ENABLED.")
        return False
    if not os.getenv("SUPABASE_URL") or not os.getenv("SUPABASE_SERVICE_ROLE_KEY"):
        logger.warning("Inline durable worker not started: Supabase credentials are missing.")
        return False
    if _background_thread and _background_thread.is_alive():
        return True
    _background_stop = threading.Event()
    _background_thread = threading.Thread(
        target=run_forever,
        args=(_background_stop,),
        name="avf-durable-worker",
        daemon=True,
    )
    _background_thread.start()
    logger.info("Inline durable experiment worker started (worker_id=%s).", WORKER_ID)
    return True


def stop_background_worker() -> None:
    """Stop the background worker during application shutdown."""
    global _background_thread, _background_stop
    if _background_stop:
        _background_stop.set()
    if _background_thread:
        _background_thread.join(timeout=5)
    _background_thread = None
    _background_stop = None


if __name__ == "__main__":
    raise SystemExit(main())
