"""PDF text extraction with a RapidOCR fallback for scanned pages."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

try:  # PyMuPDF >= 1.24 exposes the ``pymupdf`` module name.
    import pymupdf
except ImportError:  # pragma: no cover - fallback for older installs
    import fitz as pymupdf  # type: ignore[no-redef]

from .models import PageText
from .ocr import OCREngine

logger = logging.getLogger(__name__)


class PDFPasswordError(RuntimeError):
    """Raised when a PDF requires a password."""


class PDFLoader:
    """Extract text from PDFs, using OCR only when necessary."""

    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        min_text_chars: int = 30,
        ocr_dpi: int = 300,
    ) -> None:
        self.ocr_engine = ocr_engine or OCREngine()
        self.min_text_chars = max(1, int(min_text_chars))
        self.ocr_dpi = max(72, int(ocr_dpi))

    def load(self, path: Path) -> list[PageText]:
        """Extract all usable pages from ``path``."""

        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        document = pymupdf.open(path)
        try:
            if document.needs_pass:
                raise PDFPasswordError(
                    f"PDF requires a password and was skipped: {path.name}"
                )

            pages: list[PageText] = []
            for page_index, page in enumerate(document, start=1):
                text = (page.get_text("text") or "").strip()
                visible_chars = len("".join(text.split()))
                if visible_chars >= self.min_text_chars:
                    pages.append(PageText(page_number=page_index, text=text))
                    continue

                try:
                    image = self._render_page(page)
                    ocr_text, confidence = self.ocr_engine.extract(image)
                except Exception as exc:  # OCR must not abort the whole PDF
                    logger.warning(
                        "OCR failed for %s page %s: %s", path.name, page_index, exc
                    )
                    if text:
                        pages.append(
                            PageText(page_number=page_index, text=text)
                        )
                    continue

                ocr_text = ocr_text.strip()
                if ocr_text:
                    pages.append(
                        PageText(
                            page_number=page_index,
                            text=ocr_text,
                            is_ocr=True,
                            ocr_confidence=confidence,
                        )
                    )
                elif text:
                    logger.warning(
                        "OCR returned no text for %s page %s; using short text layer",
                        path.name,
                        page_index,
                    )
                    pages.append(PageText(page_number=page_index, text=text))
                else:
                    logger.warning(
                        "No text extracted from %s page %s", path.name, page_index
                    )

            return pages
        finally:
            document.close()

    def _render_page(self, page: pymupdf.Page) -> np.ndarray:
        """Render a page to a BGR numpy array for RapidOCR."""

        pixmap = page.get_pixmap(dpi=self.ocr_dpi, alpha=False)
        image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.width, pixmap.n
        )
        if pixmap.n == 4:
            image = image[:, :, :3]
        # PyMuPDF renders RGB; RapidOCR/OpenCV expects BGR.
        image = np.ascontiguousarray(image[:, :, ::-1])
        return image


def extract_pdf(
    path: Path,
    *,
    min_text_chars: int = 30,
    ocr_dpi: int = 300,
    ocr_engine: OCREngine | None = None,
) -> list[PageText]:
    """Convenience function for one-off extraction."""

    loader = PDFLoader(
        ocr_engine=ocr_engine,
        min_text_chars=min_text_chars,
        ocr_dpi=ocr_dpi,
    )
    return loader.load(path)
