"""Kimi embedding client with batching and retry support."""

from __future__ import annotations

import logging
import time

from openai import OpenAI

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when the embedding API cannot return vectors."""


class EmbeddingClient:
    """Embed text with the Kimi OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        batch_size: int = 16,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            if not self.base_url or not self.api_key:
                raise EmbeddingError(
                    "Kimi embedding configuration is incomplete. "
                    "Set KIMI_BASE_URL and KIMI_API_KEY in .env."
                )
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding per input text."""

        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
            logger.debug(
                "Embedded %s/%s chunks", min(start + len(batch), len(texts)), len(texts)
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([text])
        if not vectors:
            raise EmbeddingError("Embedding API returned no vector for the query.")
        return vectors[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._get_client().embeddings.create(
                    model=self.model,
                    input=batch,
                )
                ordered = sorted(response.data, key=lambda item: item.index)
                if len(ordered) != len(batch):
                    raise EmbeddingError(
                        f"Embedding API returned {len(ordered)} vectors for "
                        f"{len(batch)} inputs."
                    )
                return [list(item.embedding) for item in ordered]
            except Exception as exc:  # retry transient and API errors
                last_exc = exc
                if attempt < self.max_retries:
                    delay = 2 ** (attempt - 1)
                    logger.warning(
                        "Embedding attempt %s/%s failed: %s; retrying in %ss",
                        attempt,
                        self.max_retries,
                        exc,
                        delay,
                    )
                    time.sleep(delay)

        raise EmbeddingError(
            f"Embedding API failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc
