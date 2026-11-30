from __future__ import annotations

import re

import numpy as np
import pytest

from app.services.embedder import EmbeddingModel
from app.services.text_matching import (
    compile_phrase_pattern,
    contains_phrase,
    normalize_text,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# Canonical concept buckets for fast, deterministic offline semantic encoding
# aligned with the bilingual domain vocabulary in golden_dataset.json.
CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "python",
        "fastapi",
        "postgresql",
        "redis",
        "pytest",
        "microservices",
        "rest apis",
        "backend",
        "django",
        "asp.net",
        "node.js",
        "socket.io",
        "واجهات برمجية",
        "الواجهات البرمجية",
        "خلفية",
        "الخلفية",
    ),
    (
        "sql",
        "pandas",
        "power bi",
        "tableau",
        "data analysis",
        "etl",
        "statistics",
        "excel",
        "data science",
        "business informatics",
        "تحليل البيانات",
        "الاحصاء",
        "الاحصاء التطبيقي",
        "ذكاء الاعمال",
    ),
    (
        "lte",
        "5g",
        "rf planning",
        "telecommunications",
        "telecommunications engineering",
        "communications engineering",
        "electrical engineering",
        "cisco",
        "huawei",
        "transmission",
        "matlab",
        "networking",
        "هندسة الاتصالات",
        "هندسة اتصالات",
        "اتصالات",
        "الشبكات الخليوية",
        "التراسل",
    ),
    (
        "kubernetes",
        "docker",
        "terraform",
        "linux",
        "ci/cd",
        "ansible",
        "gitlab ci",
        "prometheus",
        "bash",
        "computer engineering",
        "البنية التحتية",
        "السحابية",
    ),
    (
        "siem",
        "wireshark",
        "nmap",
        "incident response",
        "splunk",
        "iso 27001",
        "firewall",
        "penetration testing",
        "cybersecurity",
        "information security",
        "network engineering",
        "امن المعلومات",
        "امن الشبكات",
        "امن سيبراني",
    ),
    (
        "react",
        "typescript",
        "flutter",
        "dart",
        "next.js",
        "tailwind css",
        "playwright",
        "selenium",
        "multimedia engineering",
        "mobile",
        "frontend",
        "تطبيقات الموبايل",
        "الموبايل",
    ),
    (
        "computer science",
        "software engineering",
        "information technology",
        "informatics engineering",
        "هندسة معلوماتية",
        "هندسه معلوماتيه",
        "هندسة برمجيات",
        "bsc",
        "bachelor",
        "بكالوريوس",
    ),
    (
        "print layout",
        "typography",
        "fine arts",
        "event coordination",
        "book binding",
        "التصميم الطباعي",
        "الفنون الجميلة",
        "مطبعة",
        "الفعاليات الثقافية",
    ),
)

_CONCEPT_PATTERNS: tuple[tuple[tuple[str, re.Pattern[str]], ...], ...] = tuple(
    tuple(
        (normalize_text(term), compile_phrase_pattern(normalize_text(term)))
        for term in group
    )
    for group in CONCEPT_GROUPS
)


def offline_concept_encode(text: str) -> list[float]:
    """Encode text into a deterministic L2-normalized domain concept vector."""
    norm_text = normalize_text(text)
    dim = len(_CONCEPT_PATTERNS)
    if not norm_text:
        return [0.0] * dim

    vec = np.zeros(dim, dtype=np.float64)
    for idx, term_patterns in enumerate(_CONCEPT_PATTERNS):
        hits = sum(
            1
            for norm_term, pattern in term_patterns
            if contains_phrase(norm_text, pattern, norm_term)
        )
        vec[idx] = float(hits)

    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return [0.0] * dim
    return (vec / norm).tolist()


class FakeSentenceTransformer:
    """Deterministic SentenceTransformer stub for unit and integration tests.

    ``normalize_embeddings`` intentionally defaults to ``False`` so tests
    immediately catch regressions if ``EmbeddingModel`` stops requesting
    normalized vectors.
    """

    def __init__(self, dimension: int = 4) -> None:
        self._dimension = dimension
        self.calls: list[dict[str, object]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.calls.append(
            {
                "sentences": list(sentences),
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
            }
        )
        rows: list[list[float]] = []
        for text in sentences:
            seed = sum(ord(ch) for ch in text) + 1
            raw = [
                ((seed * (idx + 1) * 7919 + idx * 104729) % 10000) / 10000.0 + 0.5
                for idx in range(self._dimension)
            ]
            rows.append(raw)

        vectors = np.asarray(rows, dtype=np.float64)
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
        return vectors


def make_fake_embedding_model(
    dimension: int = 4,
    model_name: str = "fake-test-model",
) -> EmbeddingModel:
    """Build an ``EmbeddingModel`` backed by ``FakeSentenceTransformer``."""
    return EmbeddingModel(
        model_name,
        _model=FakeSentenceTransformer(dimension=dimension),
    )
