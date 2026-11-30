from __future__ import annotations

import asyncio
import hmac

import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import app.main as app_main
from app.core import security as security_module
from app.core.config import settings
from app.core.security import verify_api_key
from app.main import app, validate_runtime_security

STRONG_TEST_API_KEY = "syriatel-test-secret-key-0123456789"


def _iter_effective_routes(fastapi_app):
    """Yield effective FastAPI route descriptors across included routers."""
    for route in fastapi_app.routes:
        if hasattr(route, "effective_route_contexts"):
            yield from route.effective_route_contexts()
        elif isinstance(route, APIRoute):
            yield route


def _discover_v1_operations(fastapi_app) -> list[tuple[str, str, object]]:
    """Return (path, method, route_ctx) for every registered /api/v1/* endpoint."""
    prefix = settings.API_V1_PREFIX.rstrip("/") + "/"
    operations: list[tuple[str, str, object]] = []
    for route in _iter_effective_routes(fastapi_app):
        path = getattr(route, "path", "")
        if not path.startswith(prefix):
            continue
        methods = sorted(
            m for m in (getattr(route, "methods", None) or set()) if m not in {"HEAD", "OPTIONS"}
        )
        for method in methods:
            operations.append((path, method, route))
    return operations


def _has_dependency(dependant, target_call) -> bool:
    """Recursively inspect a FastAPI Dependant tree for a target callable."""
    if dependant.call is target_call:
        return True
    return any(_has_dependency(sub, target_call) for sub in dependant.dependencies)


@pytest.fixture
def secured_client(monkeypatch):
    """TestClient configured with an explicit strong API key and no model download."""
    monkeypatch.setattr(settings, "APP_ENV", "test")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", STRONG_TEST_API_KEY)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "")
    monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_API_KEY", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_BASE_URL", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_MODEL", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_API_KEY", None)
    with TestClient(app) as client:
        yield client


# ── Route Introspection & Dynamic Auth Enforcement ─────────────────────────


def test_every_v1_route_enforces_verify_api_key_and_matches_openapi():
    operations = _discover_v1_operations(app)
    assert operations, "Expected at least one /api/v1/* route to be registered."

    discovered_pairs = {(path, method) for path, method, _ in operations}
    openapi_pairs = {
        (path, method.upper())
        for path, path_item in app.openapi()["paths"].items()
        if path.startswith(settings.API_V1_PREFIX.rstrip("/") + "/")
        for method in path_item
        if method.lower() in {"get", "post", "put", "patch", "delete"}
    }
    assert discovered_pairs == openapi_pairs
    assert {
        ("/api/v1/positions/embed", "POST"),
        ("/api/v1/candidates/ingest", "POST"),
        ("/api/v1/allocations/solve", "POST"),
        ("/api/v1/allocations/explain", "POST"),
    }.issubset(discovered_pairs)

    for path, method, route in operations:
        assert _has_dependency(route.dependant, verify_api_key), (
            f"Route {method} {path} is missing verify_api_key dependency"
        )


def test_every_v1_route_rejects_missing_empty_wrong_prefix_and_non_ascii_keys(secured_client):
    operations = _discover_v1_operations(app)
    assert operations

    invalid_header_cases = [
        ("missing", None),
        ("empty", {"X-API-Key": ""}),
        ("wrong", {"X-API-Key": "completely-wrong-api-key"}),
        ("prefix_short", {"X-API-Key": STRONG_TEST_API_KEY[:-1]}),
        ("prefix_extended", {"X-API-Key": STRONG_TEST_API_KEY + "-extra"}),
        ("non_ascii_utf8_bytes", [(b"x-api-key", "مفتاح-سري".encode("utf-8"))]),
        ("non_ascii_latin1_bytes", [(b"x-api-key", "clé-secrète".encode("latin-1"))]),
    ]

    for path, method, _ in operations:
        for case_name, headers in invalid_header_cases:
            response = secured_client.request(method, path, headers=headers)
            assert response.status_code == 401, (
                f"{method} {path} ({case_name}) returned {response.status_code}: {response.text}"
            )
            assert response.headers.get("www-authenticate") == "ApiKey"
            assert STRONG_TEST_API_KEY not in response.text

        # Positive control: valid API key passes authentication (even if payload fails 422 validation).
        authed = secured_client.request(
            method,
            path,
            headers={"X-API-Key": STRONG_TEST_API_KEY},
        )
        assert authed.status_code != 401, f"{method} {path} rejected valid X-API-Key"


def test_health_and_ready_probes_remain_accessible_without_api_key(secured_client):
    routes_by_path = {
        getattr(route, "path", ""): route for route in _iter_effective_routes(app)
    }
    for probe_path in ("/health", "/ready"):
        assert probe_path in routes_by_path
        assert not _has_dependency(routes_by_path[probe_path].dependant, verify_api_key)

    health_res = secured_client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    saved_loaded = getattr(app.state, "models_loaded", False)
    try:
        app.state.models_loaded = False
        unready_res = secured_client.get("/ready")
        assert unready_res.status_code == 503

        app.state.models_loaded = True
        ready_res = secured_client.get("/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["status"] == "ready"
    finally:
        app.state.models_loaded = saved_loaded


# ── Constant-Time Comparison & Fail-Closed Behavior ────────────────────────


def test_verify_api_key_uses_hmac_compare_digest_with_utf8_bytes(monkeypatch):
    calls: list[tuple[bytes, bytes]] = []
    real_compare_digest = hmac.compare_digest

    def spy_compare_digest(a, b):
        assert isinstance(a, bytes), f"Expected bytes for first arg, got {type(a).__name__}"
        assert isinstance(b, bytes), f"Expected bytes for second arg, got {type(b).__name__}"
        calls.append((a, b))
        return real_compare_digest(a, b)

    monkeypatch.setattr(security_module.hmac, "compare_digest", spy_compare_digest)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", STRONG_TEST_API_KEY)

    assert asyncio.run(verify_api_key(STRONG_TEST_API_KEY)) == STRONG_TEST_API_KEY
    assert calls[-1] == (
        STRONG_TEST_API_KEY.encode("utf-8"),
        STRONG_TEST_API_KEY.encode("utf-8"),
    )

    with pytest.raises(HTTPException) as wrong_exc:
        asyncio.run(verify_api_key("wrong-key"))
    assert wrong_exc.value.status_code == 401
    assert calls[-1] == (b"wrong-key", STRONG_TEST_API_KEY.encode("utf-8"))

    # Non-ASCII key passed directly must return 401 via UTF-8 byte comparison, never TypeError.
    with pytest.raises(HTTPException) as non_ascii_exc:
        asyncio.run(verify_api_key("مفتاح-سري"))
    assert non_ascii_exc.value.status_code == 401
    assert calls[-1] == ("مفتاح-سري".encode("utf-8"), STRONG_TEST_API_KEY.encode("utf-8"))

    # Non-ASCII configured secret is also supported cleanly when matching UTF-8 strings arrive.
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "مفتاح-سري-طويل-جدا-123456")
    assert asyncio.run(verify_api_key("مفتاح-سري-طويل-جدا-123456")) == "مفتاح-سري-طويل-جدا-123456"


def test_verify_api_key_fails_closed_when_configured_key_is_empty(secured_client, monkeypatch):
    operations = _discover_v1_operations(app)
    assert operations

    for empty_server_key in ("", "   "):
        monkeypatch.setattr(settings, "INTERNAL_API_KEY", empty_server_key)

        for candidate_key in (None, "", "   ", "anything"):
            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(candidate_key))
            assert exc_info.value.status_code == 401

        for path, method, _ in operations:
            for headers in (None, {"X-API-Key": ""}, {"X-API-Key": "anything"}):
                res = secured_client.request(method, path, headers=headers)
                assert res.status_code == 401


# ── Production Startup Security Checks ─────────────────────────────────────


@pytest.mark.parametrize(
    ("app_env", "weak_key"),
    [
        ("production", ""),
        ("production", "   "),
        ("production", "change-me-in-production"),
        ("production", " change-me-in-production "),
        ("production", "CHANGE-ME-IN-PRODUCTION"),
        ("production", "short-key-15chr"),
        ("production", "   too-short   "),
        (" PRODUCTION ", "change-me-in-production"),
    ],
)
def test_lifespan_raises_runtime_error_in_production_with_weak_or_default_key(
    monkeypatch, app_env, weak_key
):
    loader_calls: list[str] = []

    async def spy_loader(target_app, model_name: str) -> None:
        loader_calls.append(model_name)

    monkeypatch.setattr(app_main, "_load_embedding_model_into_state", spy_loader)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setattr(settings, "APP_ENV", app_env)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", weak_key)

    with pytest.raises(RuntimeError) as exc_info:
        with TestClient(app):
            pass

    # Startup validation must abort before background model loading starts.
    assert loader_calls == []
    if weak_key.strip():
        assert weak_key.strip() not in str(exc_info.value)


@pytest.mark.parametrize("strong_key", ["1234567890abcdef", STRONG_TEST_API_KEY])
def test_lifespan_boots_cleanly_in_production_with_strong_key(monkeypatch, strong_key):
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", strong_key)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert (
            client.post(
                "/api/v1/positions/embed",
                json={},
                headers={"X-API-Key": "change-me-in-production"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/v1/positions/embed",
                json={},
                headers={"X-API-Key": strong_key},
            ).status_code
            == 422
        )


@pytest.mark.parametrize("non_prod_env", ["development", "test", "Development"])
def test_lifespan_allows_default_key_outside_production(monkeypatch, non_prod_env):
    monkeypatch.setattr(settings, "APP_ENV", non_prod_env)
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "change-me-in-production")
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "")

    validate_runtime_security()
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
