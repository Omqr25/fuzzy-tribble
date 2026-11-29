import hashlib
import io
import json
import math
import sys
import threading
import time
import types

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient
from ortools.sat.python import cp_model

from app.api.v1 import candidates as candidate_routes
from app.core.config import settings
from app.main import app
from app.schemas.allocation import CandidateExplanation, ExplanationItemInput
from app.schemas.candidate import ParsedCV
from app.services.parser import CVParsingError
from tests.conftest import FakeSentenceTransformer, make_fake_embedding_model

AUTH_HEADERS = {"X-API-Key": settings.INTERNAL_API_KEY}


@pytest.fixture
def client(monkeypatch):
    # Prevent integration tests from downloading the real model or calling a
    # live LLM when local .env defines their settings.
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "")
    monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_API_KEY", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_BASE_URL", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_MODEL", None)
    monkeypatch.setattr(settings, "EXPLANATION_LLM_API_KEY", None)
    with TestClient(app) as test_client:
        fake_model = make_fake_embedding_model(dimension=4)
        app.state.embedding_model = fake_model
        app.state.embedding_model_version = fake_model.model_version
        app.state.models_loaded = True
        yield test_client


def make_docx(*, text: str | None = None) -> bytes:
    document = Document()
    if text is not None:
        document.add_paragraph(text)
    else:
        document.add_heading("Skills", level=1)
        document.add_paragraph("Python, FastAPI, PostgreSQL")
        document.add_heading("Experience", level=1)
        document.add_paragraph(
            "Built and maintained backend APIs, automated integration tests, and "
            "deployment pipelines. Collaborated with engineering teams on production "
            "services and documented reliable release processes."
        )
        document.add_heading("Education", level=1)
        document.add_paragraph("BSc Computer Science")
    stream = io.BytesIO()
    document.save(stream)
    return stream.getvalue()


def make_pdf_cv() -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    sections = [
        ("Skills", ["Python, FastAPI, Socket.io, ML.NET"]),
        (
            "Experience",
            [
                "Built backend APIs and maintained automated deployment pipelines across production services.",
                "Contact: 0944 123456 | person@example.com | 12345678901",
            ],
        ),
        ("Education", ["BSc Computer Science, 2020-2024"]),
    ]
    y = 72
    for heading, body_lines in sections:
        page.insert_text((72, y), heading, fontsize=15, fontname="hebo")
        y += 22
        for line in body_lines:
            page.insert_text((72, y), line, fontsize=11, fontname="helv")
            y += 18
        y += 18
    content = document.tobytes()
    document.close()
    return content


def _sample_candidate(candidate_id: str = "c1", meta_id: str | None = None) -> dict:
    return {
        "candidate_id": candidate_id,
        "metadata": {"candidate_id": meta_id or candidate_id},
        "parsed_cv": {},
        "vectors": {"skills": [1.0], "academic": [1.0], "practical": [1.0]},
    }


def _sample_position(position_id: str = "p1", min_seats: int = 0, max_seats: int = 2) -> dict:
    return {
        "position_id": position_id,
        "title": "AI Intern",
        "min_seats": min_seats,
        "max_seats": max_seats,
        "vectors": {"skills": [1.0], "academic": [1.0], "practical": [1.0]},
    }


# ── Health, Lifespan & Auth ────────────────────────────────────────────────


def test_health_and_ready_probes(client):
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert "X-Request-ID" in health_res.headers

    assert client.get("/ready").status_code == 200
    app.state.models_loaded = False
    assert client.get("/ready").status_code == 503
    app.state.models_loaded = True
    assert client.get("/ready").status_code == 200


def test_lifespan_loads_model_asynchronously_and_transitions_ready(monkeypatch):
    load_started = threading.Event()
    allow_load_finish = threading.Event()

    class StubSentenceTransformer(FakeSentenceTransformer):
        def __init__(self, model_name: str) -> None:
            load_started.set()
            assert allow_load_finish.wait(timeout=5.0)
            super().__init__(dimension=4)

    fake_st_module = types.ModuleType("sentence_transformers")
    fake_st_module.SentenceTransformer = StubSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setattr(settings, "EXTRACTION_LLM_BASE_URL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_MODEL", None)
    monkeypatch.setattr(settings, "EXTRACTION_LLM_API_KEY", None)

    with TestClient(app) as live_client:
        assert load_started.wait(timeout=2.0)
        # While loading in background, /health is alive and /ready reports 503.
        assert live_client.get("/health").status_code == 200
        assert live_client.get("/ready").status_code == 503

        allow_load_finish.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if live_client.get("/ready").status_code == 200:
                break
            time.sleep(0.01)

        assert live_client.get("/ready").status_code == 200
        res = live_client.post(
            "/api/v1/positions/embed",
            json={
                "position_id": "pos-live",
                "title": "Backend Intern",
                "required_skills": ["Python"],
            },
            headers=AUTH_HEADERS,
        )
        assert res.status_code == 200
        assert res.json()["model_version"] == "BAAI/bge-m3"


def test_lifespan_keeps_ready_at_503_when_model_load_fails(monkeypatch):
    load_attempted = threading.Event()

    def failing_loader(model_name: str):
        load_attempted.set()
        raise RuntimeError("weights missing")

    fake_st_module = types.ModuleType("sentence_transformers")
    fake_st_module.SentenceTransformer = failing_loader
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_module)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-m3")

    with TestClient(app) as live_client:
        assert load_attempted.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not live_client.app.state.model_load_task.done():
            time.sleep(0.01)
        assert live_client.get("/health").status_code == 200
        assert live_client.get("/ready").status_code == 503


def test_protected_routes_reject_missing_or_wrong_api_key(client):
    res_missing = client.post("/api/v1/positions/embed", json={})
    res_wrong = client.post(
        "/api/v1/positions/embed",
        json={},
        headers={"X-API-Key": "wrong-key"},
    )
    assert res_missing.status_code == 401
    assert res_wrong.status_code == 401


# ── Position embedding ─────────────────────────────────────────────────────


def test_position_embed_rejects_invalid_payload(client):
    bad = client.post("/api/v1/positions/embed", json={}, headers=AUTH_HEADERS)
    assert bad.status_code == 422


def test_position_embed_returns_503_without_model(client):
    saved = app.state.embedding_model
    app.state.embedding_model = None
    try:
        res = client.post(
            "/api/v1/positions/embed",
            json={
                "position_id": "pos-1",
                "title": "Backend Intern",
                "required_skills": ["PHP", "Laravel", "MySQL"],
            },
            headers=AUTH_HEADERS,
        )
        assert res.status_code == 503
    finally:
        app.state.embedding_model = saved


def test_position_embed_returns_500_when_embedding_raises(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("encoder error")

    monkeypatch.setattr(app.state.embedding_model, "encode_texts", boom)
    res = client.post(
        "/api/v1/positions/embed",
        json={
            "position_id": "pos-1",
            "title": "Backend Intern",
            "required_skills": ["Python"],
        },
        headers=AUTH_HEADERS,
    )
    assert res.status_code == 500


def test_position_embed_returns_vectors_with_model(client):
    res = client.post(
        "/api/v1/positions/embed",
        json={
            "position_id": "pos-1",
            "title": "Backend Intern",
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": ["Docker"],
            "target_majors": ["Computer Science"],
            "academic_level": "Bachelor",
            "responsibilities": "Build and maintain APIs",
            "experience_level": "Junior",
        },
        headers=AUTH_HEADERS,
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["position_id"] == "pos-1"
    assert len(payload["vectors"]["skills"]) == 4
    assert len(payload["vectors"]["academic"]) == 4
    assert len(payload["vectors"]["practical"]) == 4
    assert payload["model_version"] == "fake-test-model"


# ── Candidate ingestion ───────────────────────────────────────────────────


def test_candidate_ingest_multipart_contract(client):
    content = make_docx()
    meta = json.dumps(
        {
            "candidate_id": "cand-1",
            "city": "Damascus",
            "gpa": 85.5,
            "technical_skills": ["Python", "FastAPI"],
        }
    )
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", content, "application/octet-stream")},
        data={"metadata": meta},
    )

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["candidate_id"] == "cand-1"
    assert payload["cv_hash"] == hashlib.sha256(content).hexdigest()
    assert payload["extraction_status"] == "completed"
    assert payload["extraction_method"] == "fallback_heuristic"
    assert payload["parsed_cv"]["skills"] == ["Python", "FastAPI", "PostgreSQL"]
    assert payload["vectors"] is not None
    assert len(payload["vectors"]["skills"]) == 4
    assert len(payload["vectors"]["academic"]) == 4
    assert len(payload["vectors"]["practical"]) == 4
    assert payload["model_version"] == "fake-test-model"


def test_candidate_ingest_returns_503_without_embedding_model(client):
    saved = app.state.embedding_model
    app.state.embedding_model = None
    try:
        res = client.post(
            "/api/v1/candidates/ingest",
            headers=AUTH_HEADERS,
            files={"cv_file": ("cv.docx", make_docx(), "application/octet-stream")},
            data={"metadata": json.dumps({"candidate_id": "cand-unready"})},
        )
        assert res.status_code == 503
    finally:
        app.state.embedding_model = saved


def test_candidate_ingest_embedding_failure_returns_500(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("OOM during encode")

    monkeypatch.setattr(app.state.embedding_model, "encode_texts", boom)
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", make_docx(), "application/octet-stream")},
        data={"metadata": json.dumps({"candidate_id": "cand-oom"})},
    )
    assert res.status_code == 500


def test_candidate_ingest_real_pdf_end_to_end(client):
    content = make_pdf_cv()
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.pdf", content, "application/pdf")},
        data={"metadata": json.dumps({"candidate_id": "cand-pdf"})},
    )

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["extraction_status"] == "completed"
    assert payload["extraction_method"] == "fallback_heuristic"
    assert payload["cv_hash"] == hashlib.sha256(content).hexdigest()
    assert "Socket.io" in payload["parsed_cv"]["skills"]
    assert "ML.NET" in payload["parsed_cv"]["skills"]
    assert "0944 123456" not in payload["parsed_cv"]["experience_summary"]
    assert "2020-2024" in payload["parsed_cv"]["education_summary"]
    assert payload["vectors"] is not None
    assert payload["model_version"] == "fake-test-model"


def test_candidate_ingest_arabic_docx_end_to_end(client):
    document = Document()
    document.add_paragraph("المهارات التقنية")
    document.add_paragraph("بايثون، فاست أي بي آي، دوكر")
    document.add_paragraph("الخبرة العملية")
    document.add_paragraph(
        "تطوير واجهات برمجية خلفية واختبار الأنظمة الموزعة والعمل مع فرق هندسية لبناء خدمات مستقرة."
    )
    document.add_paragraph("التعليم")
    document.add_paragraph("بكالوريوس هندسة معلوماتية من جامعة دمشق")
    stream = io.BytesIO()
    document.save(stream)

    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("arabic_cv.docx", stream.getvalue(), "application/octet-stream")},
        data={"metadata": json.dumps({"candidate_id": "cand-ar"})},
    )

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["extraction_status"] == "completed"
    assert payload["extraction_method"] == "fallback_heuristic"
    assert payload["parsed_cv"]["skills"] == ["بايثون", "فاست أي بي آي", "دوكر"]
    assert "جامعة دمشق" in payload["parsed_cv"]["education_summary"]
    assert payload["parsed_cv"]["cv_completeness_score"] > 0.0
    assert payload["vectors"] is not None
    assert payload["model_version"] == "fake-test-model"


def test_candidate_pii_is_scrubbed_before_provider_call(client, monkeypatch):
    class CapturingProvider:
        received_markdown = None

        async def extract(self, scrubbed_markdown: str) -> ParsedCV:
            self.received_markdown = scrubbed_markdown
            return ParsedCV(skills=["Python"], cv_completeness_score=0.2)

    provider = CapturingProvider()
    monkeypatch.setattr(app.state, "cv_extraction_provider", provider, raising=False)
    content = make_docx(
        text=(
            "Experienced developer with Python, Socket.io, and API skills. Contact: "
            "private.person@example.com, https://portfolio.example.com/me, "
            "+963 944 123 456, 0944 123456, national id 12345678901. "
            "Built services, wrote automated tests, and supported deployments."
        )
    )
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", content, "application/octet-stream")},
        data={"metadata": json.dumps({"candidate_id": "cand-pii"})},
    )

    assert res.status_code == 200, res.text
    assert res.json()["extraction_method"] == "llm"
    assert provider.received_markdown is not None
    assert "Socket.io" in provider.received_markdown
    for secret in (
        "private.person@example.com",
        "https://portfolio.example.com/me",
        "+963 944 123 456",
        "0944 123456",
        "12345678901",
    ):
        assert secret not in provider.received_markdown


def test_candidate_ingest_short_document_returns_needs_ocr(client):
    content = make_docx(text="Too short")
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={
            "cv_file": (
                "cv.docx",
                content,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        data={"metadata": json.dumps({"candidate_id": "cand-short"})},
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["extraction_status"] == "needs_ocr"
    assert payload["extraction_method"] == "none"
    assert payload["parsed_cv"] is None
    assert payload["vectors"] is None
    assert "OCR" in payload["extraction_error"]


def test_candidate_ingest_surfaces_document_conversion_failure(client, monkeypatch):
    def fail_parse(*args, **kwargs):
        raise CVParsingError(
            "The validated DOCX file could not be converted.",
            cv_hash="a" * 64,
        )

    monkeypatch.setattr(candidate_routes, "parse_cv", fail_parse)
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", make_docx(), "application/octet-stream")},
        data={"metadata": json.dumps({"candidate_id": "cand-broken"})},
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["extraction_status"] == "failed"
    assert payload["extraction_method"] == "none"
    assert payload["cv_hash"] == "a" * 64
    assert payload["vectors"] is None
    assert "could not be converted" in payload["extraction_error"]


def test_candidate_ingest_rejects_mime_extension_mismatch(client):
    content = make_docx()
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.pdf", content, "application/pdf")},
        data={"metadata": json.dumps({"candidate_id": "cand-1"})},
    )
    assert res.status_code == 415


def test_candidate_ingest_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(settings, "CV_MAX_FILE_SIZE_BYTES", 512)
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", b"x" * 513, "application/octet-stream")},
        data={"metadata": json.dumps({"candidate_id": "cand-large"})},
    )
    assert res.status_code == 413


def test_candidate_ingest_rejects_malformed_json_metadata(client):
    res = client.post(
        "/api/v1/candidates/ingest",
        headers=AUTH_HEADERS,
        files={"cv_file": ("cv.docx", make_docx(), "application/octet-stream")},
        data={"metadata": "{not-valid-json"},
    )
    assert res.status_code == 422


# ── Allocation & explanation (Phase 6) ─────────────────────────────────────


def _alloc_candidate(
    candidate_id: str,
    *,
    skills_vec: list[float],
    city: str | None = "Damascus",
    gpa: float | None = 90.0,
    technical_skills: list[str] | None = None,
    cv_skills: list[str] | None = None,
    cv_completeness_score: float = 0.90,
) -> dict:
    skills_list = [] if technical_skills is None else technical_skills
    parsed_skills = skills_list if cv_skills is None else cv_skills
    return {
        "candidate_id": candidate_id,
        "metadata": {
            "candidate_id": candidate_id,
            "city": city,
            "gpa": gpa,
            "major": "Computer Science",
            "technical_skills": skills_list,
        },
        "parsed_cv": {
            "skills": parsed_skills,
            "cv_completeness_score": cv_completeness_score,
        },
        "vectors": {
            "skills": list(skills_vec),
            "academic": list(skills_vec),
            "practical": list(skills_vec),
        },
    }


def _alloc_position(
    position_id: str,
    *,
    skills_vec: list[float],
    title: str = "Engineering Intern",
    required_skills: list[str] | None = None,
    preferred_skills: list[str] | None = None,
    min_seats: int = 0,
    max_seats: int = 1,
    constraints: dict | None = None,
) -> dict:
    return {
        "position_id": position_id,
        "title": title,
        "required_skills": [] if required_skills is None else required_skills,
        "preferred_skills": [] if preferred_skills is None else preferred_skills,
        "min_seats": min_seats,
        "max_seats": max_seats,
        "constraints": {} if constraints is None else constraints,
        "vectors": {
            "skills": list(skills_vec),
            "academic": list(skills_vec),
            "practical": list(skills_vec),
        },
    }


def test_allocation_routes_reject_missing_or_wrong_api_key(client):
    for path in ("/api/v1/allocations/solve", "/api/v1/allocations/explain"):
        res_missing = client.post(path, json={})
        res_wrong = client.post(path, json={}, headers={"X-API-Key": "wrong-key"})
        assert res_missing.status_code == 401
        assert res_wrong.status_code == 401


def test_allocation_weights_must_sum_to_one(client):
    payload = {
        "candidates": [_sample_candidate()],
        "positions": [_sample_position()],
        "weights": {
            "skills_semantic": 0.9,
            "academic_semantic": 0.9,
            "practical_semantic": 0.0,
            "required_skills_lexical": 0.0,
            "preferred_skills_lexical": 0.0,
        },
    }
    res = client.post("/api/v1/allocations/solve", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 422


def test_allocation_schema_invariants(client):
    bad_seats = {
        "candidates": [_sample_candidate()],
        "positions": [_sample_position(min_seats=5, max_seats=2)],
    }
    assert (
        client.post("/api/v1/allocations/solve", json=bad_seats, headers=AUTH_HEADERS).status_code
        == 422
    )

    mismatched_id = {
        "candidates": [_sample_candidate(candidate_id="c1", meta_id="c2")],
        "positions": [_sample_position()],
    }
    assert (
        client.post(
            "/api/v1/allocations/solve", json=mismatched_id, headers=AUTH_HEADERS
        ).status_code
        == 422
    )


def test_allocation_solve_optimal_alternatives_unfilled_unassigned_locked_review_and_model_version(
    client, monkeypatch
):
    positions = [
        _alloc_position(
            "p1",
            skills_vec=[1.0, 0.0, 0.0, 0.0],
            required_skills=["Python"],
            min_seats=0,
            max_seats=1,
            constraints={"allowed_cities": ["Damascus"]},
        ),
        _alloc_position(
            "p2",
            skills_vec=[0.0, 1.0, 0.0, 0.0],
            required_skills=["SQL"],
            min_seats=0,
            max_seats=1,
            constraints={"allowed_cities": ["Damascus"], "min_gpa": 80.0},
        ),
        _alloc_position(
            "p3",
            skills_vec=[0.0, 0.0, 1.0, 0.0],
            required_skills=["Docker"],
            min_seats=0,
            max_seats=1,
            constraints={"allowed_cities": ["Damascus"]},
        ),
        _alloc_position(
            "p4",
            skills_vec=[0.0, 0.0, 0.0, 1.0],
            required_skills=["Security"],
            min_seats=1,
            max_seats=1,
            constraints={"allowed_cities": ["Homs"]},
        ),
    ]
    candidates = [
        _alloc_candidate(
            "c1",
            skills_vec=[0.85, 0.45, 0.25, math.sqrt(1.0 - (0.85**2 + 0.45**2 + 0.25**2))],
            gpa=90.0,
            technical_skills=["Python", "SQL", "Docker"],
            cv_completeness_score=0.90,
        ),
        _alloc_candidate(
            "c2",
            skills_vec=[0.0, 1.0, 0.0, 0.0],
            gpa=60.0,
            technical_skills=["SQL"],
            cv_completeness_score=0.25,
        ),
        _alloc_candidate(
            "c3",
            skills_vec=[0.1, 0.0, 0.9, math.sqrt(1.0 - (0.1**2 + 0.9**2))],
            gpa=90.0,
            technical_skills=["Docker"],
            cv_completeness_score=0.85,
        ),
        _alloc_candidate(
            "c4",
            skills_vec=[0.6, 0.0, 0.5, math.sqrt(1.0 - (0.6**2 + 0.5**2))],
            gpa=90.0,
            technical_skills=["Python", "Docker"],
            cv_completeness_score=0.85,
        ),
        _alloc_candidate(
            "c5",
            city="Tartous",
            skills_vec=[1.0, 0.0, 0.0, 0.0],
            gpa=90.0,
            technical_skills=["Python"],
            cv_completeness_score=0.85,
        ),
        _alloc_candidate(
            "c6",
            skills_vec=[0.0, 0.0, 0.0, 1.0],
            gpa=90.0,
            technical_skills=[],
            cv_completeness_score=0.85,
        ),
    ]
    payload = {
        "candidates": candidates,
        "positions": positions,
        "locked_overrides": [{"candidate_id": "c2", "position_id": "p2"}],
    }

    res = client.post("/api/v1/allocations/solve", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200, res.text
    body = res.json()

    assert body["solver_status"] == "OPTIMAL"
    assert body["model_version"] == "fake-test-model"

    assignments_by_cand = {item["candidate_id"]: item for item in body["assignments"]}
    assert set(assignments_by_cand) == {"c1", "c2", "c3"}

    c1_res = assignments_by_cand["c1"]
    assert c1_res["position_id"] == "p1"
    assert c1_res["is_locked"] is False
    assert c1_res["needs_review"] is False
    assert c1_res["review_reasons"] == []
    assert [alt["position_id"] for alt in c1_res["alternatives"]] == ["p2", "p3"]

    c2_res = assignments_by_cand["c2"]
    assert c2_res["position_id"] == "p2"
    assert c2_res["is_locked"] is True
    assert c2_res["needs_review"] is True
    reasons_text = "\n".join(c2_res["review_reasons"]).lower()
    assert "completeness" in reasons_text
    assert "locked override" in reasons_text

    assert assignments_by_cand["c3"]["position_id"] == "p3"

    assert len(body["unfilled_positions"]) == 1
    assert body["unfilled_positions"][0]["position_id"] == "p4"
    assert body["unfilled_positions"][0]["assigned_count"] == 0
    assert body["unfilled_positions"][0]["deficit"] == 1

    unassigned_by_cand = {item["candidate_id"]: item for item in body["unassigned_candidates"]}
    assert set(unassigned_by_cand) == {"c4", "c5", "c6"}
    assert unassigned_by_cand["c4"]["reason"] == "capacity_full"
    assert [alt["position_id"] for alt in unassigned_by_cand["c4"]["alternatives"]] == ["p1", "p3"]
    assert unassigned_by_cand["c5"]["reason"] == "all_ineligible"
    assert set(unassigned_by_cand["c5"]["disqualification_summary"]) == {"p1", "p2", "p3", "p4"}
    assert unassigned_by_cand["c6"]["reason"] == "below_threshold"

    # Model version fallback: "none" or missing on app.state resolves to settings.EMBEDDING_MODEL.
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-m3")
    saved_version = app.state.embedding_model_version
    try:
        app.state.embedding_model_version = "none"
        fallback_res = client.post(
            "/api/v1/allocations/solve",
            json={"candidates": [_sample_candidate()], "positions": [_sample_position()]},
            headers=AUTH_HEADERS,
        )
        assert fallback_res.status_code == 200
        assert fallback_res.json()["model_version"] == "BAAI/bge-m3"

        delattr(app.state, "embedding_model_version")
        missing_state_res = client.post(
            "/api/v1/allocations/solve",
            json={"candidates": [_sample_candidate()], "positions": [_sample_position()]},
            headers=AUTH_HEADERS,
        )
        assert missing_state_res.status_code == 200
        assert missing_state_res.json()["model_version"] == "BAAI/bge-m3"
    finally:
        app.state.embedding_model_version = saved_version

    # Settings wiring check: REVIEW_MIN_CV_COMPLETENESS from config controls needs_review.
    monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.95)
    review_res = client.post(
        "/api/v1/allocations/solve",
        json={
            "candidates": [_alloc_candidate("c1", skills_vec=[1.0, 0.0, 0.0, 0.0], cv_completeness_score=0.90)],
            "positions": [_alloc_position("p1", skills_vec=[1.0, 0.0, 0.0, 0.0])],
        },
        headers=AUTH_HEADERS,
    )
    assert review_res.status_code == 200
    assert review_res.json()["assignments"][0]["needs_review"] is True


def test_allocation_solve_domain_errors_and_infeasible_locked_overrides(client):
    dup_cand = {
        "candidates": [_sample_candidate("c1"), _sample_candidate("c1")],
        "positions": [_sample_position("p1")],
    }
    res_dup_cand = client.post("/api/v1/allocations/solve", json=dup_cand, headers=AUTH_HEADERS)
    assert res_dup_cand.status_code == 422
    assert "Duplicate candidate_id" in res_dup_cand.json()["detail"]

    dup_pos = {
        "candidates": [_sample_candidate("c1")],
        "positions": [_sample_position("p1"), _sample_position("p1")],
    }
    res_dup_pos = client.post("/api/v1/allocations/solve", json=dup_pos, headers=AUTH_HEADERS)
    assert res_dup_pos.status_code == 422
    assert "Duplicate position_id" in res_dup_pos.json()["detail"]

    unknown_lock_cand = {
        "candidates": [_sample_candidate("c1")],
        "positions": [_sample_position("p1")],
        "locked_overrides": [{"candidate_id": "missing", "position_id": "p1"}],
    }
    res_unknown_cand = client.post(
        "/api/v1/allocations/solve", json=unknown_lock_cand, headers=AUTH_HEADERS
    )
    assert res_unknown_cand.status_code == 422
    assert "Unknown candidate_id" in res_unknown_cand.json()["detail"]

    unknown_lock_pos = {
        "candidates": [_sample_candidate("c1")],
        "positions": [_sample_position("p1")],
        "locked_overrides": [{"candidate_id": "c1", "position_id": "missing"}],
    }
    res_unknown_pos = client.post(
        "/api/v1/allocations/solve", json=unknown_lock_pos, headers=AUTH_HEADERS
    )
    assert res_unknown_pos.status_code == 422
    assert "Unknown position_id" in res_unknown_pos.json()["detail"]

    conflicting_locks = {
        "candidates": [_sample_candidate("c1")],
        "positions": [_sample_position("p1"), _sample_position("p2")],
        "locked_overrides": [
            {"candidate_id": "c1", "position_id": "p1"},
            {"candidate_id": "c1", "position_id": "p2"},
        ],
    }
    res_conflict = client.post(
        "/api/v1/allocations/solve", json=conflicting_locks, headers=AUTH_HEADERS
    )
    assert res_conflict.status_code == 422
    assert "Conflicting locked_overrides" in res_conflict.json()["detail"]

    dim_mismatch = {
        "candidates": [_alloc_candidate("c1", skills_vec=[1.0, 0.0, 0.0, 0.0])],
        "positions": [_alloc_position("p1", skills_vec=[1.0, 0.0])],
    }
    res_dim = client.post("/api/v1/allocations/solve", json=dim_mismatch, headers=AUTH_HEADERS)
    assert res_dim.status_code == 422
    assert "dimension" in res_dim.json()["detail"].lower()

    over_capacity_locks = {
        "candidates": [_sample_candidate("c1"), _sample_candidate("c2")],
        "positions": [_sample_position("p1", min_seats=1, max_seats=1)],
        "locked_overrides": [
            {"candidate_id": "c1", "position_id": "p1"},
            {"candidate_id": "c2", "position_id": "p1"},
        ],
    }
    res_infeasible = client.post(
        "/api/v1/allocations/solve", json=over_capacity_locks, headers=AUTH_HEADERS
    )
    assert res_infeasible.status_code == 200, res_infeasible.text
    infeasible_body = res_infeasible.json()
    assert infeasible_body["solver_status"] == "INFEASIBLE"
    assert infeasible_body["assignments"] == []
    assert len(infeasible_body["unfilled_positions"]) == 1
    assert infeasible_body["unfilled_positions"][0]["deficit"] == 1
    assert {u["candidate_id"] for u in infeasible_body["unassigned_candidates"]} == {"c1", "c2"}


def test_allocation_solve_returns_unknown_when_cp_solver_returns_unknown(client, monkeypatch):
    monkeypatch.setattr(cp_model.CpSolver, "solve", lambda self, model: cp_model.UNKNOWN)

    payload = {
        "candidates": [
            _alloc_candidate(
                "c1",
                skills_vec=[1.0, 0.0, 0.0, 0.0],
                technical_skills=["Python"],
            )
        ],
        "positions": [
            _alloc_position(
                "p1",
                skills_vec=[1.0, 0.0, 0.0, 0.0],
                required_skills=["Python"],
                min_seats=1,
                max_seats=1,
            )
        ],
    }

    res = client.post("/api/v1/allocations/solve", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["solver_status"] == "UNKNOWN"
    assert body["solver_status"] != "INFEASIBLE"
    assert body["assignments"] == []
    assert len(body["unfilled_positions"]) == 1
    assert body["unfilled_positions"][0]["position_id"] == "p1"
    assert body["unfilled_positions"][0]["deficit"] == 1
    assert len(body["unassigned_candidates"]) == 1
    assert body["unassigned_candidates"][0]["candidate_id"] == "c1"
    assert body["unassigned_candidates"][0]["reason"] == "capacity_full"


def test_review_min_cv_completeness_parity_between_solve_and_explain(client, monkeypatch):
    monkeypatch.setattr(settings, "REVIEW_MIN_CV_COMPLETENESS", 0.70)

    p1 = _alloc_position("p1", skills_vec=[1.0, 0.0, 0.0, 0.0], required_skills=["Python"])
    p2 = _alloc_position("p2", skills_vec=[0.0, 1.0, 0.0, 0.0], required_skills=["SQL"])
    c_low = _alloc_candidate(
        "c-low",
        skills_vec=[1.0, 0.0, 0.0, 0.0],
        technical_skills=["Python"],
        cv_completeness_score=0.60,
    )
    c_ok = _alloc_candidate(
        "c-ok",
        skills_vec=[0.0, 1.0, 0.0, 0.0],
        technical_skills=["SQL"],
        cv_completeness_score=0.75,
    )

    solve_res = client.post(
        "/api/v1/allocations/solve",
        json={"candidates": [c_low, c_ok], "positions": [p1, p2]},
        headers=AUTH_HEADERS,
    )
    assert solve_res.status_code == 200, solve_res.text
    solve_body = solve_res.json()
    assert solve_body["solver_status"] == "OPTIMAL"

    assignments_by_cand = {a["candidate_id"]: a for a in solve_body["assignments"]}
    assert assignments_by_cand["c-low"]["needs_review"] is True
    assert any("0.60 < 0.70" in reason for reason in assignments_by_cand["c-low"]["review_reasons"])
    assert assignments_by_cand["c-ok"]["needs_review"] is False
    assert assignments_by_cand["c-ok"]["review_reasons"] == []

    explain_payload = {
        "items": [
            {
                "candidate": c_low,
                "assigned_position": None,
                "alternatives": [p1],
                "needs_review": False,
                "review_reasons": [],
                "unassigned_reason": "capacity_full",
            },
            {
                "candidate": c_ok,
                "assigned_position": None,
                "alternatives": [p2],
                "needs_review": False,
                "review_reasons": [],
                "unassigned_reason": "capacity_full",
            },
        ]
    }

    # 1. Deterministic fallback respects settings.REVIEW_MIN_CV_COMPLETENESS.
    assert getattr(app.state, "allocation_explanation_provider", None) is None
    det_res = client.post("/api/v1/allocations/explain", json=explain_payload, headers=AUTH_HEADERS)
    assert det_res.status_code == 200, det_res.text
    det_expls = {e["candidate_id"]: e for e in det_res.json()["explanations"]}
    assert det_expls["c-low"]["position_id"] is None
    assert det_expls["c-low"]["uncertainty"] is not None
    assert "0.60 < 0.70" in det_expls["c-low"]["uncertainty"]
    assert "completeness" in det_expls["c-low"]["uncertainty"].lower()
    assert det_expls["c-ok"]["position_id"] is None
    assert det_expls["c-ok"]["uncertainty"] is None

    # 2. Custom allocation_explanation_provider returning uncertainty=None also respects 0.70.
    class NullUncertaintyProvider:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
            self.calls.append(item.candidate.candidate_id)
            return CandidateExplanation(
                candidate_id=item.candidate.candidate_id,
                position_id=None,
                supporting_evidence=[f"Provider evidence for {item.candidate.candidate_id}"],
                missing_requirements=[],
                uncertainty=None,
            )

    provider = NullUncertaintyProvider()
    monkeypatch.setattr(app.state, "allocation_explanation_provider", provider, raising=False)
    llm_res = client.post("/api/v1/allocations/explain", json=explain_payload, headers=AUTH_HEADERS)
    assert llm_res.status_code == 200, llm_res.text
    assert provider.calls == ["c-low", "c-ok"]
    llm_expls = {e["candidate_id"]: e for e in llm_res.json()["explanations"]}
    assert llm_expls["c-low"]["position_id"] is None
    assert llm_expls["c-low"]["uncertainty"] is not None
    assert "0.60 < 0.70" in llm_expls["c-low"]["uncertainty"]
    assert "completeness" in llm_expls["c-low"]["uncertainty"].lower()
    assert llm_expls["c-ok"]["position_id"] is None
    assert llm_expls["c-ok"]["uncertainty"] is None


def test_allocation_explain_contract(client):
    bad = client.post("/api/v1/allocations/explain", json={"items": []}, headers=AUTH_HEADERS)
    assert bad.status_code == 422

    pos = _alloc_position(
        "p1",
        skills_vec=[1.0, 0.0, 0.0, 0.0],
        required_skills=["Python", "Docker"],
    )
    good = client.post(
        "/api/v1/allocations/explain",
        json={
            "items": [
                {
                    "candidate": _alloc_candidate(
                        "c1",
                        skills_vec=[1.0, 0.0, 0.0, 0.0],
                        technical_skills=["Python"],
                        cv_completeness_score=0.85,
                    ),
                    "assigned_position": pos,
                    "score": 0.80,
                },
                {
                    "candidate": _alloc_candidate(
                        "c2",
                        skills_vec=[0.0, 1.0, 0.0, 0.0],
                        technical_skills=[],
                        cv_completeness_score=0.75,
                    ),
                    "assigned_position": None,
                    "alternatives": [pos],
                    "needs_review": True,
                    "review_reasons": ["Near minimum threshold"],
                },
                {
                    "candidate": _alloc_candidate(
                        "c3",
                        skills_vec=[1.0, 0.0, 0.0, 0.0],
                        technical_skills=["Python"],
                        cv_completeness_score=0.85,
                    ),
                    "assigned_position": pos,
                    "score": 0.70,
                    "is_locked": True,
                    "needs_review": True,
                    "review_reasons": ["Locked override"],
                },
                {
                    "candidate": _alloc_candidate(
                        "c4",
                        skills_vec=[1.0, 0.0, 0.0, 0.0],
                        technical_skills=["Python", "Docker"],
                        cv_completeness_score=0.85,
                    ),
                    "assigned_position": None,
                    "alternatives": [pos],
                    "needs_review": False,
                    "unassigned_reason": "capacity_full",
                },
            ]
        },
        headers=AUTH_HEADERS,
    )
    assert good.status_code == 200, good.text
    explanations = good.json()["explanations"]
    assert len(explanations) == 4

    assert explanations[0]["candidate_id"] == "c1"
    assert explanations[0]["position_id"] == "p1"
    assert any("Python" in s for s in explanations[0]["supporting_evidence"])
    assert any("Docker" in s for s in explanations[0]["missing_requirements"])
    assert explanations[0]["uncertainty"] is None

    assert explanations[1]["candidate_id"] == "c2"
    assert explanations[1]["position_id"] is None
    assert explanations[1]["uncertainty"] == "Near minimum threshold"

    assert explanations[2]["candidate_id"] == "c3"
    assert explanations[2]["position_id"] == "p1"
    assert "Placement set by HR locked override." in explanations[2]["supporting_evidence"]
    assert explanations[2]["uncertainty"] == "Locked override"

    assert explanations[3]["candidate_id"] == "c4"
    assert explanations[3]["position_id"] is None
    assert any("capacity_full" in s for s in explanations[3]["missing_requirements"])
    assert any("Python" in s and "Docker" in s for s in explanations[3]["supporting_evidence"])
    assert explanations[3]["uncertainty"] is None


def test_allocation_explain_mocked_provider_preserves_review_uncertainty_and_o_n_calls(
    client, monkeypatch
):
    class CountingExplanationProvider:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def explain(self, item: ExplanationItemInput) -> CandidateExplanation:
            self.calls.append(item.candidate.candidate_id)
            return CandidateExplanation(
                candidate_id="tampered-candidate",
                position_id="tampered-position",
                supporting_evidence=[f"Provider evidence for {item.candidate.candidate_id}"],
                missing_requirements=[],
                uncertainty=None,
            )

    provider = CountingExplanationProvider()
    monkeypatch.setattr(app.state, "allocation_explanation_provider", provider, raising=False)

    pos = _alloc_position("p1", skills_vec=[1.0, 0.0, 0.0, 0.0], required_skills=["Python"])
    payload = {
        "items": [
            {
                "candidate": _alloc_candidate("c1", skills_vec=[1.0, 0.0, 0.0, 0.0]),
                "assigned_position": pos,
                "needs_review": False,
            },
            {
                "candidate": _alloc_candidate(
                    "c2",
                    skills_vec=[1.0, 0.0, 0.0, 0.0],
                    cv_completeness_score=0.30,
                ),
                "assigned_position": pos,
                "needs_review": True,
                "review_reasons": ["Low CV completeness score (0.30 < 0.40)."],
            },
            {
                "candidate": _alloc_candidate(
                    "c3",
                    skills_vec=[0.0, 1.0, 0.0, 0.0],
                    cv_completeness_score=0.25,
                ),
                "assigned_position": None,
                "alternatives": [pos],
                "needs_review": True,
                "review_reasons": [],
            },
        ]
    }

    res = client.post("/api/v1/allocations/explain", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200, res.text
    explanations = res.json()["explanations"]

    assert provider.calls == ["c1", "c2", "c3"]
    assert len(explanations) == 3

    assert explanations[0]["candidate_id"] == "c1"
    assert explanations[0]["position_id"] == "p1"
    assert explanations[0]["supporting_evidence"] == ["Provider evidence for c1"]
    assert explanations[0]["uncertainty"] is None

    assert explanations[1]["candidate_id"] == "c2"
    assert explanations[1]["position_id"] == "p1"
    assert explanations[1]["uncertainty"] == "Low CV completeness score (0.30 < 0.40)."

    assert explanations[2]["candidate_id"] == "c3"
    assert explanations[2]["position_id"] is None
    assert explanations[2]["uncertainty"] is not None
    assert "0.25" in explanations[2]["uncertainty"]

    monkeypatch.setattr(settings, "EXPLANATION_MAX_CONCURRENCY", 0)
    bad_concurrency = client.post(
        "/api/v1/allocations/explain",
        json={"items": [{"candidate": _sample_candidate()}]},
        headers=AUTH_HEADERS,
    )
    assert bad_concurrency.status_code == 422


def test_full_four_endpoint_allocation_workflow(client):
    pos_specs = [
        {
            "position_id": "pos-backend",
            "title": "Backend Engineering Intern",
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": ["PostgreSQL"],
            "target_majors": ["Computer Science"],
            "academic_level": "Bachelor",
            "responsibilities": "Build and maintain Python backend APIs.",
            "min_seats": 1,
            "max_seats": 1,
            "constraints": {"allowed_cities": ["Damascus"]},
        },
        {
            "position_id": "pos-data",
            "title": "Data Analytics Intern",
            "required_skills": ["SQL", "Pandas"],
            "preferred_skills": ["PowerBI"],
            "target_majors": ["Data Science"],
            "academic_level": "Bachelor",
            "responsibilities": "Build SQL and Pandas analytics pipelines.",
            "min_seats": 1,
            "max_seats": 1,
            "constraints": {"allowed_cities": ["Damascus"]},
        },
    ]

    positions_for_solve = []
    for spec in pos_specs:
        embed_payload = {
            "position_id": spec["position_id"],
            "title": spec["title"],
            "required_skills": spec["required_skills"],
            "preferred_skills": spec["preferred_skills"],
            "target_majors": spec["target_majors"],
            "academic_level": spec["academic_level"],
            "responsibilities": spec["responsibilities"],
        }
        embed_res = client.post(
            "/api/v1/positions/embed", json=embed_payload, headers=AUTH_HEADERS
        )
        assert embed_res.status_code == 200, embed_res.text
        embed_body = embed_res.json()
        assert embed_body["model_version"] == "fake-test-model"
        positions_for_solve.append(
            {
                "position_id": spec["position_id"],
                "title": spec["title"],
                "required_skills": spec["required_skills"],
                "preferred_skills": spec["preferred_skills"],
                "responsibilities": spec["responsibilities"],
                "min_seats": spec["min_seats"],
                "max_seats": spec["max_seats"],
                "constraints": spec["constraints"],
                "vectors": embed_body["vectors"],
            }
        )

    data_doc = Document()
    data_doc.add_heading("Skills", level=1)
    data_doc.add_paragraph("SQL, Pandas, PowerBI")
    data_doc.add_heading("Experience", level=1)
    data_doc.add_paragraph(
        "Built analytical data pipelines, automated reporting queries, and delivered "
        "executive dashboards using SQL and Pandas across multiple data warehouses."
    )
    data_doc.add_heading("Education", level=1)
    data_doc.add_paragraph("BSc Data Science")
    data_stream = io.BytesIO()
    data_doc.save(data_stream)

    candidate_inputs = [
        (
            make_docx(),
            {
                "candidate_id": "cand-backend",
                "city": "Damascus",
                "gpa": 88.0,
                "major": "Computer Science",
                "technical_skills": ["Python", "FastAPI"],
            },
        ),
        (
            data_stream.getvalue(),
            {
                "candidate_id": "cand-data",
                "city": "Damascus",
                "gpa": 86.0,
                "major": "Data Science",
                "technical_skills": ["SQL", "Pandas"],
            },
        ),
        (
            make_docx(),
            {
                "candidate_id": "cand-overflow",
                "city": "Damascus",
                "gpa": 84.0,
                "major": "Computer Science",
                "technical_skills": ["Python", "FastAPI"],
            },
        ),
    ]

    candidates_for_solve = []
    for cv_bytes, metadata in candidate_inputs:
        ingest_res = client.post(
            "/api/v1/candidates/ingest",
            headers=AUTH_HEADERS,
            files={"cv_file": ("cv.docx", cv_bytes, "application/octet-stream")},
            data={"metadata": json.dumps(metadata)},
        )
        assert ingest_res.status_code == 200, ingest_res.text
        ingest_body = ingest_res.json()
        assert ingest_body["extraction_status"] == "completed"
        assert ingest_body["vectors"] is not None
        candidates_for_solve.append(
            {
                "candidate_id": metadata["candidate_id"],
                "metadata": metadata,
                "parsed_cv": ingest_body["parsed_cv"],
                "vectors": ingest_body["vectors"],
            }
        )

    solve_res = client.post(
        "/api/v1/allocations/solve",
        json={
            "candidates": candidates_for_solve,
            "positions": positions_for_solve,
            "locked_overrides": [
                {"candidate_id": "cand-backend", "position_id": "pos-backend"}
            ],
        },
        headers=AUTH_HEADERS,
    )
    assert solve_res.status_code == 200, solve_res.text
    solve_body = solve_res.json()
    assert solve_body["solver_status"] == "OPTIMAL"
    assert solve_body["model_version"] == "fake-test-model"
    assert solve_body["unfilled_positions"] == []

    assignments_by_cand = {a["candidate_id"]: a for a in solve_body["assignments"]}
    assert set(assignments_by_cand) == {"cand-backend", "cand-data"}
    assert assignments_by_cand["cand-backend"]["position_id"] == "pos-backend"
    assert assignments_by_cand["cand-backend"]["is_locked"] is True
    assert assignments_by_cand["cand-data"]["position_id"] == "pos-data"
    assert assignments_by_cand["cand-data"]["is_locked"] is False

    unassigned_by_cand = {u["candidate_id"]: u for u in solve_body["unassigned_candidates"]}
    assert set(unassigned_by_cand) == {"cand-overflow"}
    assert unassigned_by_cand["cand-overflow"]["reason"] == "capacity_full"
    assert [alt["position_id"] for alt in unassigned_by_cand["cand-overflow"]["alternatives"]]

    cand_by_id = {c["candidate_id"]: c for c in candidates_for_solve}
    pos_by_id = {p["position_id"]: p for p in positions_for_solve}

    explain_items = [
        {
            "candidate": cand_by_id[a["candidate_id"]],
            "assigned_position": pos_by_id[a["position_id"]],
            "score": a["score"],
            "score_breakdown": a["score_breakdown"],
            "alternatives": [pos_by_id[alt["position_id"]] for alt in a["alternatives"]],
            "is_locked": a["is_locked"],
            "needs_review": a["needs_review"],
            "review_reasons": a["review_reasons"],
        }
        for a in solve_body["assignments"]
    ] + [
        {
            "candidate": cand_by_id[u["candidate_id"]],
            "assigned_position": None,
            "alternatives": [pos_by_id[alt["position_id"]] for alt in u["alternatives"]],
            "unassigned_reason": u["reason"],
            "needs_review": False,
            "review_reasons": [],
        }
        for u in solve_body["unassigned_candidates"]
    ]
    explain_res = client.post(
        "/api/v1/allocations/explain",
        json={"items": explain_items},
        headers=AUTH_HEADERS,
    )
    assert explain_res.status_code == 200, explain_res.text
    explanations_by_cand = {e["candidate_id"]: e for e in explain_res.json()["explanations"]}
    assert set(explanations_by_cand) == {"cand-backend", "cand-data", "cand-overflow"}
    assert explanations_by_cand["cand-backend"]["position_id"] == "pos-backend"
    assert explanations_by_cand["cand-data"]["position_id"] == "pos-data"
    assert explanations_by_cand["cand-overflow"]["position_id"] is None

    backend_evidence = "\n".join(explanations_by_cand["cand-backend"]["supporting_evidence"])
    data_evidence = "\n".join(explanations_by_cand["cand-data"]["supporting_evidence"])
    overflow_missing = "\n".join(explanations_by_cand["cand-overflow"]["missing_requirements"])
    assert "Placement set by HR locked override." in explanations_by_cand["cand-backend"]["supporting_evidence"]
    assert "Placement set by HR locked override." not in explanations_by_cand["cand-data"]["supporting_evidence"]
    assert "Python" in backend_evidence and "FastAPI" in backend_evidence
    assert "SQL" in data_evidence and "Pandas" in data_evidence
    assert "capacity_full" in overflow_missing
