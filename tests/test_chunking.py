from __future__ import annotations

from app.chunking import chunk_page, parse_part_number, split_text
from app.models import PageText


def test_split_text_respects_max_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, max_chars=200, overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert chunks[0][-20:] in chunks[1]


def test_split_text_prefers_paragraph_breaks() -> None:
    paragraphs = [f"Paragraph {i}. " + ("content " * 30) for i in range(8)]
    text = "\n\n".join(paragraphs)
    chunks = split_text(text, max_chars=300, overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert any("Paragraph 7" in chunk for chunk in chunks)


def test_parse_part_number() -> None:
    assert parse_part_number("TMF630_REST_API_Design_Guidelines_Part1_v4.2.0.pdf") == 1
    assert parse_part_number("TMF630_REST_API_Design_Guidelines_Part_2_v4.0.0.pdf") == 2
    assert parse_part_number("TMF630_REST_API_Design_Guidelines_Part_7_v4.0.0.pdf") == 7
    assert parse_part_number("unrelated.pdf") == 0


def test_chunk_page_metadata() -> None:
    page = PageText(
        page_number=41,
        text="A resource representation must include a self link. " * 20,
        is_ocr=True,
        ocr_confidence=0.91,
    )
    chunks = chunk_page(
        page,
        source_file="TMF630_REST_API_Design_Guidelines_Part_2_v4.0.0.pdf",
        part=2,
        file_hash="a" * 64,
        max_chars=300,
        overlap=40,
    )

    assert len(chunks) >= 1
    first = chunks[0]
    assert first.part == 2
    assert first.page == 41
    assert first.is_ocr is True
    assert first.ocr_confidence == 0.91
    metadata = first.metadata()
    assert metadata["source_file"].endswith("Part_2_v4.0.0.pdf")
    assert metadata["chunk_id"] == first.id
    assert metadata["char_count"] == len(first.text)
