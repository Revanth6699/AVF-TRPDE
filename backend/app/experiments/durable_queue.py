from __future__ import annotations

import os
from typing import Any
from uuid import UUID

import requests


class DurableQueueError(RuntimeError):
    """Raised when the Supabase durable experiment queue is unavailable."""


def _config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise DurableQueueError(
            "Durable experiment execution requires SUPABASE_URL and "
            "SUPABASE_SERVICE_ROLE_KEY."
        )
    return url, key


def _headers() -> dict[str, str]:
    _, key = _config()
    return {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }


def _request(method: str, url: str, **kwargs: Any) -> requests.Response:
    try:
        return requests.request(method, url, timeout=30, **kwargs)
    except requests.RequestException as exc:
        raise DurableQueueError("Supabase durable queue request failed.") from exc


def _rpc(name: str, payload: dict[str, Any]) -> Any:
    url, _ = _config()
    response = _request(
        "POST",
        f"{url}/rest/v1/rpc/{name}",
        headers=_headers(),
        json=payload,
    )
    if response.status_code >= 400:
        raise DurableQueueError(
            f"Supabase queue RPC '{name}' failed "
            f"({response.status_code}): {response.text[:400]}"
        )
    if not response.content:
        return None
    return response.json()


def enqueue_job(experiment_name: str) -> dict[str, Any]:
    result = _rpc("enqueue_avf_job", {"p_experiment_name": experiment_name})
    if isinstance(result, list):
        result = result[0] if result else None
    if not isinstance(result, dict) or not result.get("id"):
        raise DurableQueueError("Supabase did not return a durable job identifier.")
    return result


def claim_job(worker_id: str, lease_seconds: int = 180) -> dict[str, Any] | None:
    result = _rpc(
        "claim_avf_job",
        {"p_worker_id": worker_id, "p_lease_seconds": lease_seconds},
    )
    if isinstance(result, list):
        result = result[0] if result else None
    return result if isinstance(result, dict) else None


def heartbeat(job_id: str, worker_id: str, lease_seconds: int = 180) -> bool:
    return bool(
        _rpc(
            "heartbeat_avf_job",
            {
                "p_job_id": str(UUID(job_id)),
                "p_worker_id": worker_id,
                "p_lease_seconds": lease_seconds,
            },
        )
    )


def finish_job(
    job_id: str,
    worker_id: str,
    final_status: str,
    error: str | None = None,
) -> bool:
    if final_status not in {"completed", "failed", "cancelled"}:
        raise ValueError("Invalid final job status.")
    return bool(
        _rpc(
            "finish_avf_job",
            {
                "p_job_id": str(UUID(job_id)),
                "p_worker_id": worker_id,
                "p_status": final_status,
                "p_error": error,
            },
        )
    )


def request_cancel(experiment_name: str) -> bool:
    return bool(
        _rpc("cancel_avf_job", {"p_experiment_name": experiment_name})
    )


def get_job(job_id: str) -> dict[str, Any] | None:
    url, _ = _config()
    response = _request(
        "GET",
        f"{url}/rest/v1/avf_jobs",
        headers=_headers(),
        params={
            "select": "id,experiment_name,status,worker_id,lease_expires_at,attempts,last_error",
            "id": f"eq.{UUID(job_id)}",
            "limit": "1",
        },
    )
    if response.status_code >= 400:
        raise DurableQueueError(
            f"Supabase queue read failed ({response.status_code}): {response.text[:400]}"
        )
    rows = response.json()
    return rows[0] if rows else None


def get_active_job(experiment_name: str) -> dict[str, Any] | None:
    url, _ = _config()
    response = requests.get(
        f"{url}/rest/v1/avf_jobs",
        headers=_headers(),
        params={
            "select": "id,experiment_name,status,worker_id,lease_expires_at,attempts,last_error",
            "experiment_name": f"eq.{experiment_name}",
            "status": "in.(queued,running,cancel_requested)",
            "order": "created_at.desc",
            "limit": "1",
        },
        timeout=15,
    )
    if response.status_code >= 400:
        raise DurableQueueError(
            f"Supabase queue read failed ({response.status_code}): {response.text[:400]}"
        )
    rows = response.json()
    return rows[0] if rows else None

def get_latest_job(experiment_name: str) -> dict[str, Any] | None:
    url, _ = _config()
    response = requests.get(
        f"{url}/rest/v1/avf_jobs",
        headers=_headers(),
        params={
            "select": "id,experiment_name,status,worker_id,lease_expires_at,attempts,last_error",
            "experiment_name": f"eq.{experiment_name}",
            "order": "created_at.desc",
            "limit": "1",
        },
        timeout=15,
    )
    if response.status_code >= 400:
        raise DurableQueueError(
            f"Supabase queue read failed ({response.status_code}): {response.text[:400]}"
        )
    rows = response.json()
    return rows[0] if rows else None
