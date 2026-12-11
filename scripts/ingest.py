"""Ingest TMF630 PDFs into the local ChromaDB index.

Usage (from the application root):

    python -m scripts.ingest
    python -m scripts.ingest --dry-run
    python -m scripts.ingest --force
    python -m scripts.ingest --limit 1
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from app.chunking import chunk_page, parse_part_number  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.embeddings import EmbeddingClient  # noqa: E402
from app.pdf_loader import PDFLoader  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402

logger = logging.getLogger("tmf-ingest")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest TMF630 PDFs into ChromaDB."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=None,
        help="Directory containing PDFs (default: data/docs).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index PDFs even when their hash is unchanged.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and chunk PDFs without calling Kimi or writing to ChromaDB.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N PDFs.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def _pdfs(docs_dir: Path, limit: int | None) -> list[Path]:
    files = sorted(docs_dir.glob("*.pdf"), key=lambda path: path.name.lower())
    if limit is not None:
        files = files[: max(0, limit)]
    return files


def _chunks_for_pdf(
    loader: PDFLoader,
    settings: Settings,
    pdf_path: Path,
    file_hash: str,
):
    pages = loader.load(pdf_path)
    part = parse_part_number(pdf_path.name)
    chunks = []
    ocr_pages = 0
    for page in pages:
        if page.is_ocr:
            ocr_pages += 1
        chunks.extend(
            chunk_page(
                page,
                source_file=pdf_path.name,
                part=part,
                file_hash=file_hash,
                max_chars=settings.chunk_size,
                overlap=settings.chunk_overlap,
            )
        )
    return pages, chunks, ocr_pages, part


def dry_run(settings: Settings, pdfs: list[Path]) -> int:
    loader = PDFLoader(
        min_text_chars=settings.ocr_min_text_chars,
        ocr_dpi=settings.ocr_dpi,
    )
    total_pages = 0
    total_ocr = 0
    total_chunks = 0
    for pdf_path in pdfs:
        file_hash = sha256_file(pdf_path)
        try:
            pages, chunks, ocr_pages, part = _chunks_for_pdf(
                loader, settings, pdf_path, file_hash
            )
        except Exception as exc:
            logger.error("%s: %s", pdf_path.name, exc)
            continue

        total_pages += len(pages)
        total_ocr += ocr_pages
        total_chunks += len(chunks)
        print(
            f"{pdf_path.name}: part={part} pages={len(pages)} "
            f"ocr_pages={ocr_pages} chunks={len(chunks)}"
        )

    print(
        f"\nDry run summary: pdfs={len(pdfs)} pages={total_pages} "
        f"ocr_pages={total_ocr} chunks={total_chunks}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        for logger_name in ("httpx", "httpx2", "httpcore", "openai"):
            logging.getLogger(logger_name).setLevel(logging.WARNING)

    settings = get_settings()
    docs_dir = (args.docs_dir or settings.docs_dir).resolve()
    if not docs_dir.exists():
        logger.error("Docs directory does not exist: %s", docs_dir)
        return 2

    pdfs = _pdfs(docs_dir, args.limit)
    if not pdfs:
        logger.error("No PDFs found in %s", docs_dir)
        return 2

    print(f"Application: {settings.app_name}")
    print(f"Docs directory: {docs_dir}")
    print(f"PDFs: {len(pdfs)}")

    if args.dry_run:
        return dry_run(settings, pdfs)

    if not settings.kimi_configured:
        logger.error(
            "Kimi configuration is incomplete. Set KIMI_BASE_URL, "
            "KIMI_API_KEY, and KIMI_EMBEDDING_MODEL in %s/.env",
            APP_ROOT,
        )
        return 2

    loader = PDFLoader(
        min_text_chars=settings.ocr_min_text_chars,
        ocr_dpi=settings.ocr_dpi,
    )
    embedder = EmbeddingClient(
        base_url=settings.kimi_base_url,
        api_key=settings.kimi_api_key,
        model=settings.kimi_embedding_model,
        batch_size=settings.embedding_batch_size,
        timeout=settings.request_timeout,
    )
    store = VectorStore(settings.chroma_dir, settings.collection_name)

    indexed = 0
    skipped = 0
    failed = 0
    total_chunks = 0

    for position, pdf_path in enumerate(pdfs, start=1):
        print(f"\n[{position}/{len(pdfs)}] {pdf_path.name}")
        file_hash = sha256_file(pdf_path)
        existing = store.get_indexed_file(pdf_path.name)
        if existing and existing.file_hash == file_hash and not args.force:
            print("  skipped (unchanged)")
            skipped += 1
            continue

        try:
            pages, chunks, ocr_pages, part = _chunks_for_pdf(
                loader, settings, pdf_path, file_hash
            )
            if not chunks:
                logger.warning("No chunks produced; file skipped.")
                failed += 1
                continue

            print(
                f"  pages={len(pages)} ocr_pages={ocr_pages} "
                f"chunks={len(chunks)} part={part}"
            )
            embeddings = embedder.embed_texts([chunk.text for chunk in chunks])
            if existing:
                store.delete_by_source_file(pdf_path.name)
            store.add_chunks(chunks, embeddings)
            indexed += 1
            total_chunks += len(chunks)
            print(f"  indexed {len(chunks)} chunks")
        except Exception as exc:
            logger.exception("Failed to ingest %s: %s", pdf_path.name, exc)
            failed += 1

    print(
        f"\nIngestion summary: indexed={indexed} skipped={skipped} "
        f"failed={failed} chunks_added={total_chunks} "
        f"collection_total={store.count()}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
