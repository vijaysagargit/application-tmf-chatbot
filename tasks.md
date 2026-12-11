# Tasks - application-tmf-chatbot

## Phase 1 - Spec Kit
- [x] Confirm application name and root folder.
- [x] Confirm seven TMF630 PDFs are present in `data/docs`.
- [x] Confirm Part 1 opens without a password.
- [x] Create `constitution.md`.
- [x] Create `specs/feature.md`.
- [x] Create `plan.md`.
- [x] Create `tasks.md`.

## Phase 2 - Configuration and dependencies
- [x] Create `requirements.txt`.
- [x] Create `.env.example`.
- [x] Create `.env` with local Kimi settings.
- [x] Create `.gitignore`.
- [x] Install `chromadb`, `pymupdf`, and `rapidocr_onnxruntime`.

## Phase 3 - Core ingestion modules
- [x] Implement `app/config.py`.
- [x] Implement `app/ocr.py`.
- [x] Implement `app/pdf_loader.py` with text extraction and OCR fallback.
- [x] Implement `app/chunking.py` with part parsing and overlap.
- [x] Implement `app/embeddings.py` with batching and retries.
- [x] Implement `app/vector_store.py` with ChromaDB persistence.

## Phase 4 - Retrieval and answer generation
- [x] Implement `app/retrieval.py`.
- [x] Implement `app/llm.py` with the TMF system prompt.
- [x] Implement `app/models.py`.
- [x] Normalize model citations to `[Part X, p. Y]`.

## Phase 5 - CLI ingestion
- [x] Implement `scripts/ingest.py`.
- [x] Support `--force`, `--dry-run`, and `--limit`.
- [x] Print extraction/OCR/chunk summary.
- [x] Verify unchanged PDFs are skipped on a second run.

## Phase 6 - API and UI
- [x] Implement `app/main.py`.
- [x] Add `/`, `/health`, `/query`, and `/documents`.
- [x] Build `app/static/index.html`.
- [x] Render answers, citations, source cards, and indexed documents.

## Phase 7 - Tests
- [x] Add `tests/conftest.py`.
- [x] Add chunking tests.
- [x] Add PDF loader tests with mocked OCR.
- [x] Add ChromaDB vector store tests.
- [x] Add API tests with fake services.
- [x] Add citation normalization tests.
- [x] Run `python -m pytest` (14 tests passed).

## Phase 8 - Real-corpus validation
- [x] Run ingestion in dry-run mode.
- [x] Run full ingestion against all seven PDFs.
- [x] Verify document counts.
- [x] Ask a text-page question and verify citations.
- [x] Ask a pagination question and verify multi-part citations.
- [x] Ask a question whose answer is not in TMF630 and verify the "not found" response.
- [x] Validate OCR fallback with a real rendered-image smoke test.
- [x] Start the API and verify the UI and JSON endpoints.

## Phase 9 - Documentation
- [x] Write `README.md` with setup, ingestion, and run instructions.
- [x] Document configuration keys and troubleshooting.

## Validation results

- Dry run: 7 PDFs, 301 pages, 431 chunks, 0 OCR pages (the corpus has a text layer).
- Full ingestion: 431 chunks stored in ChromaDB.
- Idempotent rerun: 7 PDFs skipped, 0 chunks added.
- Unit tests: 14 passed.
- Live API: `/health` returned `ok`, `/documents` returned 7 files and 431 chunks, `/` served the UI.
- OCR smoke test: RapidOCR recognized rendered text with 0.91 confidence.
- Grounded query: resource creation answered with 201 Created and citations `[Part 1, p. 22]` / `[Part 1, p. 55]`.
- Out-of-scope query: returned the not-found answer with no source cards.
