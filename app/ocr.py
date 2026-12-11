"""Lazy RapidOCR wrapper used for scanned PDF pages."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class OCREngine:
    """Thin wrapper around RapidOCR.

    RapidOCR is imported lazily so the rest of the app can start even when the
    OCR dependency is not installed or no page needs OCR.
    """

    def __init__(self, min_confidence: float = 0.5) -> None:
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self._engine: Any | None = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract(self, image: np.ndarray) -> tuple[str, float]:
        """Return recognized text and mean confidence for a BGR image."""

        engine = self._get_engine()
        raw = engine(image)

        # RapidOCR returns ``(result, elapsed)`` in current releases.  Older
        # releases returned the result list directly.
        if isinstance(raw, tuple) and len(raw) == 2:
            result, _elapsed = raw
        else:  # pragma: no cover - compatibility path
            result = raw

        if not result:
            return "", 0.0

        lines: list[str] = []
        scores: list[float] = []
        for item in result:
            if not item or len(item) < 3:
                continue
            text = str(item[1]).strip()
            try:
                score = float(item[2])
            except (TypeError, ValueError):
                score = 0.0
            if text and score >= self.min_confidence:
                lines.append(text)
                scores.append(score)

        if not lines:
            return "", 0.0

        mean_score = sum(scores) / len(scores)
        return "\n".join(lines), mean_score
