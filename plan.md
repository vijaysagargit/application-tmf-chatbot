# Plan — application-tmf-chatbot

## Architecture

```
TMF630 PDFs (Parts 1–7)
        │
        ▼
PyMuPDF page extraction
        │
        ├─ text >= OCR_MIN_TEXT_CHARS ──► use text layer
        └─ text too short ──► render at OCR_DPI ──► RapidOCR
        │
        ▼
Page text + metadata
        │
        ▼
Chunker (CHUNK_SIZE, CHUNK_OVERLAP)
        │
        ▼
Kimi embeddings (batched)
        │
        ▼
ChromaDB persistent index (data/chroma)
        │
        ▼
FastAPI /query ──► Kimi chat completion ──► answer + sources
```

## Components

| Module | Responsibility |
|--------|----------------|
| `app/config.py` | Load `.env`, validate settings, expose `Settings` |
| `app/ocr.py` | Lazy RapidOCR wrapper |
| `app/pdf_loader.py` | PyMuPDF extraction, OCR fallback, page metadata |
| `app/chunking.py` | Paragraph-aware chunking and part parsing |
| `app/embeddings.py` | Kimi embedding client with batching and retries |
| `app/vector_store.py` | ChromaDB persistence, add/delete/query/list |
| `app/retrieval.py` | Query embedding + top-k retrieval |
| `app/llm.py` | TMF system prompt and Kimi chat completion |
| `app/models.py` | Pydantic request/response models |
| `app/main.py` | FastAPI routes and service wiring |
| `scripts/ingest.py` | CLI ingestion |
| `app/static/index.html` | Chat UI |

## Data model

ChromaDB collection `tmf630_chunks`:

| Field | Type | Example |
|-------|------|---------|
| `id` | string | `a1b2c3d4e5f6:41:0` |
| `embedding` | float list | Kimi embedding |
| `document` | string | chunk text |
| `metadata.source_file` | string | `...Part_2_v4.0.0.pdf` |
| `metadata.part` | int | `2` |
| `metadata.page` | int | `41` |
| `metadata.chunk_index` | int | `0` |
| `metadata.chunk_id` | string | `a1b2c3d4e5f6:41:0` |
| `metadata.file_hash` | string | SHA-256 |
| `metadata.is_ocr` | bool | `false` |
| `metadata.ocr_confidence` | float | `0.0` or OCR mean |
| `metadata.char_count` | int | `1180` |

## Ingestion flow

1. Read settings from `application-tmf-chatbot/.env`.
2. Scan `data/docs/*.pdf`.
3. Compute SHA-256 for each PDF.
4. If the store already has chunks for the same `source_file` and `file_hash`
   and `--force` is not set, skip the file.
5. Delete any existing chunks for that `source_file`.
6. For each page:
   - Extract text.
   - If text is too short, render and OCR.
7. Chunk each page.
8. Embed chunks in batches.
9. Add chunks to ChromaDB.
10. Print a summary.

## Query flow

1. Validate the question.
2. Embed the question with Kimi.
3. Query ChromaDB for `top_k` nearest chunks.
4. Build a context block with numbered sources.
5. Call Kimi with the TMF system prompt.
6. Return the answer plus structured sources.

## System prompt

The prompt instructs the model to:

- Answer only from the provided TMF630 context.
- Cite every factual statement as `[Part X, p. Y]`.
- Say “I could not find this in the indexed TMF630 guidelines” when the context
  is insufficient.
- Never invent endpoints, fields, HTTP methods, status codes, or rules.

## Error handling

| Failure | Behavior |
|---------|----------|
| PDF cannot be opened | log error, skip file, continue |
| PDF requires a password | log error, skip file, continue |
| Page has no text and OCR fails | log warning, skip page, continue |
| Embedding API fails | retry with backoff, then fail that file |
| ChromaDB write fails | log error, leave previous index intact |
| No retrieved chunks | return “not found” answer with empty sources |
| LLM API fails | return HTTP 503 with a clear message |

## Configuration

`.env` keys:

```env
KIMI_BASE_URL=
KIMI_API_KEY=
KIMI_MODEL=corp-chat-std
KIMI_EMBEDDING_MODEL=corp-embed-v1

DOCS_DIR=data/docs
CHROMA_DIR=data/chroma
COLLECTION_NAME=tmf630_chunks
TOP_K=5
CHUNK_SIZE=1200
CHUNK_OVERLAP=150
OCR_MIN_TEXT_CHARS=30
OCR_DPI=300
OCR_MIN_CONFIDENCE=0.5
EMBEDDING_BATCH_SIZE=16
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=1200
APP_PORT=8010
```

## Security

- `.env` is git-ignored.
- No secrets are logged or returned by the API.
- The server binds to `127.0.0.1` by default.
- All file paths are resolved relative to the application root.

## Testing

- Unit tests for chunking boundaries and overlap.
- PDF loader test with a generated text PDF and a mocked OCR engine.
- ChromaDB test using a temporary persistence directory.
- API test with fake services for health and query.
- Manual ingestion of all seven PDFs, followed by question/answer checks.
