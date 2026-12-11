"""Question embedding and top-k retrieval."""

from __future__ import annotations

from .embeddings import EmbeddingClient
from .models import RetrievedChunk, Source
from .vector_store import VectorStore


class Retriever:
    """Retrieve the most relevant TMF630 chunks for a question."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: VectorStore,
        default_top_k: int = 5,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.default_top_k = max(1, int(default_top_k))

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        limit = max(1, int(top_k or self.default_top_k))
        query_vector = self.embedder.embed_query(question)
        return self.store.query(query_vector, top_k=limit)


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Build a numbered context block for the LLM prompt."""

    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        ocr_note = "yes" if chunk.is_ocr else "no"
        blocks.append(
            f"[{index}] Part {chunk.part}, page {chunk.page} "
            f"(source: {chunk.source_file}, OCR: {ocr_note}, "
            f"similarity: {chunk.score:.2f})\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def to_sources(chunks: list[RetrievedChunk]) -> list[Source]:
    return [
        Source(
            file=chunk.source_file,
            part=chunk.part,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            score=chunk.score,
            is_ocr=chunk.is_ocr,
            ocr_confidence=chunk.ocr_confidence,
        )
        for chunk in chunks
    ]
