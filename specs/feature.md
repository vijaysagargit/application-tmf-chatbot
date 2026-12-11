# Feature Specification — TMF630 RAG Chatbot

## 1. Overview

Build a local web application that answers questions about the TMF630 REST API
Design Guidelines. The source corpus is seven PDFs:

- `TMF630_REST_API_Design_Guidelines_Part1_v4.2.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_2_v4.0.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_3_v4.0.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_4_v4.0.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_5_v4.0.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_6_v4.0.0.pdf`
- `TMF630_REST_API_Design_Guidelines_Part_7_v4.0.0.pdf`

The app extracts text with PyMuPDF, uses RapidOCR for pages without a usable text
layer, chunks the content, embeds it with Kimi, stores vectors in ChromaDB, and
answers questions with Kimi using retrieved context.

## 2. Users and goals

| User | Goal |
|------|------|
| API designer | Find the TMF630 rule for a resource, method, status code, or payload pattern |
| Developer | Get a short answer with a citation to the relevant TMF630 part and page |
| Maintainer | Re-index PDFs safely and inspect which documents are indexed |

## 3. Functional requirements

### FR-1 — PDF discovery
- The ingestion CLI scans `data/docs` for `*.pdf`.
- Files are processed in sorted order.
- The app reports how many PDFs were found.

### FR-2 — Text extraction
- For each PDF page, extract text with PyMuPDF.
- If the page text contains at least `OCR_MIN_TEXT_CHARS` non-whitespace
  characters, use the text layer.
- Record `is_ocr = false`.

### FR-3 — OCR fallback
- If a page has less than `OCR_MIN_TEXT_CHARS`, render the page at
  `OCR_DPI` and run RapidOCR.
- Filter OCR lines below `OCR_MIN_CONFIDENCE`.
- Record `is_ocr = true` and the mean OCR confidence.
- If OCR fails, log a warning and skip the page.

### FR-4 — Chunking
- Split page text into chunks of at most `CHUNK_SIZE` characters.
- Use `CHUNK_OVERLAP` characters of overlap between adjacent chunks.
- Preserve paragraph boundaries where possible.
- Each chunk carries source file, part number, page number, chunk index, file
  hash, OCR flag, and character count.

### FR-5 — Part metadata
- Parse the TMF630 part number from the filename, e.g. `Part1`, `Part_2`,
  `Part_7`.
- Store the part number as an integer in ChromaDB metadata.

### FR-6 — Embeddings
- Embed chunks with `KIMI_EMBEDDING_MODEL` using the Kimi OpenAI-compatible API.
- Batch embeddings to avoid rate limits.
- Retry transient API failures with exponential backoff.

### FR-7 — Vector storage
- Persist embeddings in ChromaDB at `data/chroma`.
- Use cosine distance.
- Collection name is configurable, default `tmf630_chunks`.
- Re-indexing a file deletes its previous chunks first.

### FR-8 — Query
- `POST /query` accepts a question and optional `top_k`.
- Embed the question, retrieve the top-k chunks, and build a context block.
- Call `KIMI_MODEL` with a TMF-specific system prompt.
- Return the answer and structured sources.

### FR-9 — Citations
- The answer must cite sources as `[Part X, p. Y]`.
- The response includes source metadata for UI display.

### FR-10 — Documents endpoint
- `GET /documents` returns indexed file names, part numbers, and chunk counts.

### FR-11 — Health endpoint
- `GET /health` reports app status, ChromaDB chunk count, and whether Kimi
  configuration is present.

### FR-12 — Chat UI
- `GET /` serves a local chat page.
- The UI shows the answer, citations, source cards, and a documents panel.
- The UI must not require external CDNs or internet-hosted assets.

## 4. Non-functional requirements

- **Local only:** bind to `127.0.0.1`; default port `8010`.
- **Self-contained:** all application files under `application-tmf-chatbot`.
- **Configurable:** settings come from `application-tmf-chatbot/.env`.
- **Observable:** ingestion prints progress and a final summary; the API returns
  clear error messages.
- **Testable:** core modules can be tested without calling the real Kimi API.
- **Idempotent:** repeated ingestion of unchanged PDFs is a no-op.

## 5. API contract

### `GET /health`

```json
{
  "status": "ok",
  "app": "application-tmf-chatbot",
  "chunks": 412,
  "kimi_configured": true
}
```

### `POST /query`

Request:

```json
{
  "question": "What HTTP status code should be returned after creating a resource?",
  "top_k": 5
}
```

Response:

```json
{
  "answer": "TMF630 recommends ... [Part 2, p. 41]",
  "sources": [
    {
      "file": "TMF630_REST_API_Design_Guidelines_Part_2_v4.0.0.pdf",
      "part": 2,
      "page": 41,
      "chunk_id": "a1b2c3d4:41:0",
      "score": 0.87,
      "is_ocr": false
    }
  ],
  "retrieved": 5
}
```

### `GET /documents`

```json
{
  "documents": [
    {
      "file": "TMF630_REST_API_Design_Guidelines_Part_1_v4.2.0.pdf",
      "part": 1,
      "chunks": 58
    }
  ],
  "total_chunks": 412
}
```

## 6. Acceptance criteria

1. Running `python -m scripts.ingest` indexes all seven PDFs.
2. Re-running the command skips unchanged PDFs.
3. A question answerable from a text page returns a citation to the right part
   and page.
4. A page that requires OCR is processed with RapidOCR, and the resulting
   chunks carry `is_ocr: true`. This is covered by unit tests and a real
   rendered-image OCR smoke test.
5. A question not covered by TMF630 returns a clear “not found” answer.
6. `uvicorn app.main:app --port 8010` serves the UI and API.
7. Unit tests pass with `python -m pytest`.

## 7. Out of scope

- User authentication and multi-user sessions.
- Uploading PDFs through the browser.
- Hybrid BM25 search (can be added later).
- Other TMF document families.
- Cloud deployment.
