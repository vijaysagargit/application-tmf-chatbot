"""Paragraph-aware chunking and TMF630 part-number parsing."""

from __future__ import annotations

import re
from pathlib import Path

from .models import Chunk, PageText

PART_RE = re.compile(r"part[\s_\-]*(\d+)", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_part_number(source_file: str) -> int:
    """Extract the TMF630 part number from a file name.

    Examples: ``..._Part1_v4.2.0.pdf`` -> ``1``; ``..._Part_7_...`` -> ``7``.
    Returns ``0`` when no part number can be found.
    """

    match = PART_RE.search(Path(source_file).stem)
    return int(match.group(1)) if match else 0


def _find_split(text: str, start: int, end: int, min_chunk: int) -> int:
    """Find the best boundary between ``min_chunk`` and ``end``."""

    search_start = min(start + min_chunk, end)
    for delimiter in ("\n\n", "\n", ". ", " "):
        index = text.rfind(delimiter, search_start, end)
        if index != -1:
            return index + len(delimiter)
    return end


def split_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks.

    The chunker prefers paragraph breaks, then line breaks, sentence ends, and
    word boundaries.  It falls back to a hard character split only when a
    single run of text has no usable boundary.
    """

    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    overlap = max(0, min(int(overlap), max_chars // 2))
    text = normalize_text(text)
    if not text:
        return []

    min_chunk = max(1, max_chars - overlap)
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + max_chars, text_length)
        if end < text_length:
            end = _find_split(text, start, end, min_chunk)

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(start + 1, end - overlap)
        # Start at a word boundary when the overlap lands inside a word.
        if (
            next_start < text_length
            and not text[next_start].isspace()
            and not text[next_start - 1].isspace()
        ):
            boundary = text.find(" ", next_start, end)
            if boundary != -1:
                next_start = boundary + 1
        start = next_start

    return chunks


def chunk_page(
    page: PageText,
    *,
    source_file: str,
    part: int,
    file_hash: str,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[Chunk]:
    """Turn one extracted page into searchable chunks."""

    chunks: list[Chunk] = []
    for index, text in enumerate(
        split_text(page.text, max_chars=max_chars, overlap=overlap)
    ):
        chunk_id = f"{file_hash[:16]}:{page.page_number}:{index}"
        chunks.append(
            Chunk(
                id=chunk_id,
                text=text,
                source_file=source_file,
                part=int(part),
                page=int(page.page_number),
                chunk_index=index,
                chunk_id=chunk_id,
                file_hash=file_hash,
                is_ocr=bool(page.is_ocr),
                ocr_confidence=float(page.ocr_confidence),
                char_count=len(text),
            )
        )
    return chunks
