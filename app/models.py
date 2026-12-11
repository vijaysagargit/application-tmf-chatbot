"""Shared data models for application-tmf-chatbot."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single PDF page."""

    page_number: int
    text: str
    is_ocr: bool = False
    ocr_confidence: float = 0.0


@dataclass(frozen=True)
class Chunk:
    """A single searchable chunk of a PDF page."""

    id: str
    text: str
    source_file: str
    part: int
    page: int
    chunk_index: int
    chunk_id: str
    file_hash: str
    is_ocr: bool
    ocr_confidence: float
    char_count: int

    def metadata(self) -> dict[str, Any]:
        """Return ChromaDB-compatible metadata (no ``None`` values)."""
        return {
            "source_file": self.source_file,
            "part": int(self.part),
            "page": int(self.page),
            "chunk_index": int(self.chunk_index),
            "chunk_id": self.chunk_id,
            "file_hash": self.file_hash,
            "is_ocr": bool(self.is_ocr),
            "ocr_confidence": float(self.ocr_confidence),
            "char_count": int(self.char_count),
        }


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a vector search."""

    text: str
    source_file: str
    part: int
    page: int
    chunk_id: str
    is_ocr: bool
    score: float
    ocr_confidence: float = 0.0


@dataclass(frozen=True)
class IndexedFile:
    """Summary metadata for one indexed PDF."""

    source_file: str
    part: int
    file_hash: str


# ---------------------------------------------------------------------------
# API request / response models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, description="Question about TMF630")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for the number of retrieved chunks",
    )


class Source(BaseModel):
    file: str
    part: int
    page: int
    chunk_id: str
    score: float
    is_ocr: bool
    ocr_confidence: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    retrieved: int = 0


class DocumentInfo(BaseModel):
    file: str
    part: int
    chunks: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo] = Field(default_factory=list)
    total_chunks: int = 0


class HealthResponse(BaseModel):
    status: str
    app: str
    chunks: int
    kimi_configured: bool
    detail: str | None = None
