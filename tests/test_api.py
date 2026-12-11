from __future__ import annotations

from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.models import RetrievedChunk


class FakeStore:
    def count(self) -> int:
        return 12

    def list_documents(self):
        return [{"file": "Part_2.pdf", "part": 2, "chunks": 12}]


class FakeRetriever:
    def retrieve(self, question: str, top_k: int | None = None):
        return [
            RetrievedChunk(
                text="TMF630 says to return 201 Created. [Part 2, p. 41]",
                source_file="Part_2.pdf",
                part=2,
                page=41,
                chunk_id="abc:41:0",
                is_ocr=False,
                score=0.91,
            )
        ]


class FakeAnswerer:
    def answer(self, question: str, chunks) -> str:
        return "Return 201 Created. [Part 2, p. 41]"


def _services() -> main.Services:
    settings = Settings(
        kimi_base_url="https://example.test/v1",
        kimi_api_key="test-key",
        kimi_embedding_model="test-embed",
    )
    return main.Services(
        settings=settings,
        embedder=None,  # type: ignore[arg-type]
        store=FakeStore(),  # type: ignore[arg-type]
        retriever=FakeRetriever(),  # type: ignore[arg-type]
        answerer=FakeAnswerer(),  # type: ignore[arg-type]
    )


def test_health_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(main, "get_services", lambda: _services())
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["chunks"] == 12


def test_query_endpoint_returns_sources(monkeypatch) -> None:
    monkeypatch.setattr(main, "get_services", lambda: _services())
    client = TestClient(main.app)

    response = client.post(
        "/query",
        json={"question": "Which status code is returned after creating a resource?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert "201" in body["answer"]
    assert body["retrieved"] == 1
    assert body["sources"][0]["part"] == 2
    assert body["sources"][0]["page"] == 41


def test_query_rejects_blank_question(monkeypatch) -> None:
    monkeypatch.setattr(main, "get_services", lambda: _services())
    client = TestClient(main.app)

    response = client.post("/query", json={"question": "   "})

    assert response.status_code == 400


def test_documents_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(main, "get_services", lambda: _services())
    client = TestClient(main.app)

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_chunks"] == 12
    assert response.json()["documents"][0]["file"] == "Part_2.pdf"
