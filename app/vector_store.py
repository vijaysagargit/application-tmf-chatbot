"""ChromaDB persistence and similarity search."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .models import Chunk, IndexedFile, RetrievedChunk

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when the vector store cannot be opened or queried."""


class VectorStore:
    """Persistent ChromaDB collection for TMF630 chunks."""

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "tmf630_chunks",
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        persist_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Could not open ChromaDB collection {collection_name!r}: {exc}"
            ) from exc

    def count(self) -> int:
        return int(self.collection.count())

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}"
            )
        if not chunks:
            return

        self.collection.add(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata() for chunk in chunks],
        )

    def delete_by_source_file(self, source_file: str) -> None:
        """Delete every chunk belonging to a PDF."""

        self.collection.delete(where={"source_file": source_file})

    def get_indexed_file(self, source_file: str) -> IndexedFile | None:
        """Return the indexed hash for a file, or ``None`` when absent."""

        result = self.collection.get(
            where={"source_file": source_file},
            include=["metadatas"],
            limit=1,
        )
        metadatas = result.get("metadatas") or []
        if not metadatas:
            return None
        metadata = metadatas[0] or {}
        return IndexedFile(
            source_file=str(metadata.get("source_file", source_file)),
            part=int(metadata.get("part", 0) or 0),
            file_hash=str(metadata.get("file_hash", "")),
        )

    def query(
        self,
        embedding: list[float],
        *,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or self.count() == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": int(top_k),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        result = self.collection.query(**kwargs)
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            score = 1.0 - float(distance)
            score = max(0.0, min(1.0, score))
            retrieved.append(
                RetrievedChunk(
                    text=str(document or ""),
                    source_file=str(metadata.get("source_file", "")),
                    part=int(metadata.get("part", 0) or 0),
                    page=int(metadata.get("page", 0) or 0),
                    chunk_id=str(metadata.get("chunk_id", "")),
                    is_ocr=bool(metadata.get("is_ocr", False)),
                    score=round(score, 4),
                    ocr_confidence=float(metadata.get("ocr_confidence", 0.0) or 0.0),
                )
            )
        return retrieved

    def list_documents(self) -> list[dict[str, Any]]:
        """Return per-file chunk counts."""

        result = self.collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []

        counts: dict[str, dict[str, Any]] = {}
        for metadata in metadatas:
            metadata = metadata or {}
            source_file = str(metadata.get("source_file", ""))
            if not source_file:
                continue
            entry = counts.setdefault(
                source_file,
                {
                    "file": source_file,
                    "part": int(metadata.get("part", 0) or 0),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1

        return sorted(
            counts.values(),
            key=lambda item: (int(item["part"]), str(item["file"])),
        )
