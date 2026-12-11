"""FastAPI application for the TMF630 RAG chatbot."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .embeddings import EmbeddingClient
from .llm import NOT_FOUND_ANSWER, TMFAnswerer, is_not_found_answer
from .models import (
    DocumentInfo,
    DocumentsResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from .retrieval import Retriever, to_sources
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

app = FastAPI(title="application-tmf-chatbot")
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@dataclass
class Services:
    settings: Settings
    embedder: EmbeddingClient
    store: VectorStore
    retriever: Retriever
    answerer: TMFAnswerer


@lru_cache(maxsize=1)
def get_services() -> Services:
    """Build and cache application services."""

    settings = get_settings()
    settings.ensure_directories()
    embedder = EmbeddingClient(
        base_url=settings.kimi_base_url,
        api_key=settings.kimi_api_key,
        model=settings.kimi_embedding_model,
        batch_size=settings.embedding_batch_size,
        timeout=settings.request_timeout,
    )
    store = VectorStore(settings.chroma_dir, settings.collection_name)
    retriever = Retriever(embedder, store, default_top_k=settings.top_k)
    answerer = TMFAnswerer(
        base_url=settings.kimi_base_url,
        api_key=settings.kimi_api_key,
        model=settings.kimi_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        timeout=settings.request_timeout,
    )
    return Services(
        settings=settings,
        embedder=embedder,
        store=store,
        retriever=retriever,
        answerer=answerer,
    )


def reset_services_cache() -> None:
    """Clear cached services (used by tests and local reloads)."""

    get_services.cache_clear()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_path = static_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Chat UI is missing.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    chunks = 0
    detail: str | None = None
    try:
        services = get_services()
        chunks = services.store.count()
    except Exception as exc:
        detail = str(exc)
        logger.exception("Health check could not open vector store")

    configured = settings.kimi_configured
    if detail:
        status = "error"
    elif configured:
        status = "ok"
    else:
        status = "degraded"
        detail = "Kimi configuration is incomplete."

    return HealthResponse(
        status=status,
        app=settings.app_name,
        chunks=chunks,
        kimi_configured=configured,
        detail=detail,
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty.")

    settings = get_settings()
    if not settings.kimi_configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "Kimi is not configured. Set KIMI_BASE_URL, KIMI_API_KEY, "
                "and KIMI_EMBEDDING_MODEL in application-tmf-chatbot/.env."
            ),
        )

    try:
        services = get_services()
    except Exception as exc:
        logger.exception("Could not initialize services")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        chunks = services.retriever.retrieve(question, request.top_k)
    except Exception as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval failed: {exc}",
        ) from exc

    if not chunks:
        return QueryResponse(answer=NOT_FOUND_ANSWER, sources=[], retrieved=0)

    try:
        answer = services.answerer.answer(question, chunks)
    except Exception as exc:
        logger.exception("Answer generation failed")
        raise HTTPException(
            status_code=503,
            detail=f"Answer generation failed: {exc}",
        ) from exc

    sources = [] if is_not_found_answer(answer) else to_sources(chunks)
    return QueryResponse(
        answer=answer,
        sources=sources,
        retrieved=len(chunks),
    )


@app.get("/documents", response_model=DocumentsResponse)
async def documents() -> DocumentsResponse:
    try:
        services = get_services()
        rows = services.store.list_documents()
        total = services.store.count()
    except Exception as exc:
        logger.exception("Could not list documents")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return DocumentsResponse(
        documents=[DocumentInfo(**row) for row in rows],
        total_chunks=total,
    )


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=settings.app_port,
    )
