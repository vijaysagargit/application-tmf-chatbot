from __future__ import annotations

from pathlib import Path

import pymupdf

from app.pdf_loader import PDFLoader


class FakeOCR:
    def __init__(self, text: str = "Scanned TMF630 content", confidence: float = 0.93):
        self.text = text
        self.confidence = confidence
        self.calls = 0

    def extract(self, image):
        self.calls += 1
        return self.text, self.confidence


def _text_pdf(path: Path) -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "TMF630 text layer content. " * 20)
    document.save(str(path))
    document.close()


def _blank_pdf(path: Path) -> None:
    document = pymupdf.open()
    document.new_page()
    document.save(str(path))
    document.close()


def test_text_layer_is_used_without_ocr(tmp_path: Path) -> None:
    pdf_path = tmp_path / "text.pdf"
    _text_pdf(pdf_path)
    ocr = FakeOCR()

    pages = PDFLoader(ocr_engine=ocr, min_text_chars=20).load(pdf_path)

    assert len(pages) == 1
    assert "TMF630 text layer content" in pages[0].text
    assert pages[0].is_ocr is False
    assert ocr.calls == 0


def test_blank_page_uses_ocr(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    _blank_pdf(pdf_path)
    ocr = FakeOCR(text="Scanned TMF630 rule", confidence=0.88)

    pages = PDFLoader(ocr_engine=ocr, min_text_chars=20).load(pdf_path)

    assert len(pages) == 1
    assert pages[0].text == "Scanned TMF630 rule"
    assert pages[0].is_ocr is True
    assert pages[0].ocr_confidence == 0.88
    assert ocr.calls == 1
