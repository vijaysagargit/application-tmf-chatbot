from __future__ import annotations

from pathlib import Path

from app.models import Chunk
from app.vector_store import VectorStore


def _chunk(chunk_id: str, text: str, source_file: str, page: int) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        source_file=source_file,
        part=2,
        page=page,
        chunk_index=0,
        chunk_id=chunk_id,
        file_hash="a" * 64,
        is_ocr=False,
        ocr_confidence=0.0,
        char_count=len(text),
    )


def test_vector_store_add_query_and_delete(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma", "test_chunks")
    first = _chunk("id-1", "first TMF630 rule", "Part_2.pdf", 10)
    second = _chunk("id-2", "second TMF630 rule", "Part_3.pdf", 20)

    store.add_chunks([first, second], [[1.0, 0.0], [0.0, 1.0]])

    assert store.count() == 2
    indexed = store.get_indexed_file("Part_2.pdf")
    assert indexed is not None
    assert indexed.file_hash == "a" * 64

    results = store.query([1.0, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0].source_file == "Part_2.pdf"
    assert results[0].page == 10
    assert results[0].score > 0.9

    store.delete_by_source_file("Part_2.pdf")
    assert store.get_indexed_file("Part_2.pdf") is None
    assert store.count() == 1


def test_vector_store_lists_documents(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma", "test_chunks")
    store.add_chunks(
        [
            _chunk("id-1", "one", "Part_2.pdf", 10),
            _chunk("id-2", "two", "Part_2.pdf", 11),
        ],
        [[1.0, 0.0], [1.0, 0.0]],
    )

    documents = store.list_documents()

    assert len(documents) == 1
    assert documents[0]["file"] == "Part_2.pdf"
    assert documents[0]["chunks"] == 2
