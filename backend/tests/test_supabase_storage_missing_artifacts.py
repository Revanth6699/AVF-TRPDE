from __future__ import annotations

import pytest

from backend.app.storage import RecordNotFoundError, StorageError, SupabaseDuckDBStorage


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)
        self.content = b""

    def json(self):
        return self._payload


def _storage() -> SupabaseDuckDBStorage:
    store = SupabaseDuckDBStorage.__new__(SupabaseDuckDBStorage)
    store._supabase_url = "https://example.supabase.co"
    store._supabase_key = "service-role-test-key"
    store._supabase_enabled = True
    return store


def test_supabase_storage_400_no_such_key_is_a_missing_record(monkeypatch) -> None:
    import backend.app.storage as storage_module

    monkeypatch.setattr(
        storage_module.requests,
        "request",
        lambda *args, **kwargs: _Response(
            400,
            {
                "statusCode": "404",
                "error": "not_found",
                "message": "Object not found",
                "code": "NoSuchKey",
            },
        ),
    )

    with pytest.raises(RecordNotFoundError, match="was not found"):
        _storage()._storage_request("GET", "artifacts/exp/checkpoint.json")


def test_supabase_storage_unrelated_400_remains_storage_error(monkeypatch) -> None:
    import backend.app.storage as storage_module

    monkeypatch.setattr(
        storage_module.requests,
        "request",
        lambda *args, **kwargs: _Response(
            400, {"error": "invalid_request", "message": "Malformed request"}
        ),
    )

    with pytest.raises(StorageError, match="request failed"):
        _storage()._storage_request("GET", "artifacts/exp/checkpoint.json")
