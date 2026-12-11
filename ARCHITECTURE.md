# TMF630 Chatbot - High-Level Architecture

**Application:** `application-tmf-chatbot`<br>
**Runtime:** local host, Python 3.13, `127.0.0.1:8010`<br>
**Corpus:** 7 TMF630 PDFs (included unmodified), 301 pages, 431 chunks, 4096-dim embeddings

This document describes the implemented architecture. It traces two paths:

1. **Ingestion pipeline** - offline CLI: PDF -> text/OCR -> chunks -> embeddings -> ChromaDB.
2. **Search pipeline** - online API: question -> query embedding -> top-k retrieval -> grounded Kimi answer -> citations and source cards.

The diagrams are Mermaid and render in GitHub and the VS Code Markdown preview. They label the technology used at each step; the tables after the diagrams expand on versions, configuration, and responsibilities.

## 1. System context

```mermaid
flowchart LR
  subgraph CLIENT["Client - local browser"]
    UI["Chat UI<br/>HTML5 + CSS3 + vanilla JS<br/>Fetch API"]
  end

  subgraph APP["Application host - local + Python 3.13"]
    API["FastAPI + Uvicorn<br/>app/main.py<br/>127.0.0.1:8010"]
    RET["Retriever<br/>app/retrieval.py"]
    ANS["TMFAnswerer<br/>app/llm.py"]
    EMB["EmbeddingClient<br/>app/embeddings.py"]
    VS["VectorStore<br/>app/vector_store.py"]
    ING["Ingestion CLI<br/>scripts/ingest.py"]
    LOAD["PDFLoader + OCREngine<br/>app/pdf_loader.py + app/ocr.py"]
  end

  subgraph DATA["Local persistent data"]
    DOCS[("data/docs<br/>7 TMF630 PDFs")]
    CHROMA[("data/chroma<br/>ChromaDB HNSW index<br/>collection tmf630_chunks")]
  end

  subgraph EXT["External platform"]
    KEMB["Kimi embeddings via LiteLLM<br/>corp-embed-v1<br/>OpenAI-compatible /v1/embeddings"]
    KCHAT["Kimi chat via LiteLLM<br/>corp-chat-std<br/>OpenAI-compatible /v1/chat/completions"]
  end

  UI -->|"HTTP localhost:8010"| API
  API -.->|"HTML / JSON"| UI
  API --> RET
  API --> ANS
  RET --> EMB
  RET --> VS
  ANS --> KCHAT
  EMB --> KEMB
  ING --> LOAD
  DOCS --> LOAD
  ING --> EMB
  ING --> VS
  VS -->|"add / query / delete"| CHROMA
  CHROMA -->|"matches / counts"| VS

  classDef local fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef data fill:#dcfce7,stroke:#16a34a,color:#0f172a
  classDef external fill:#fef3c7,stroke:#d97706,color:#0f172a
  class API,RET,ANS,EMB,VS,ING,LOAD local
  class DOCS,CHROMA data
  class KEMB,KCHAT external
```

**Key boundaries**

- The browser and all application code run on the same local machine; the UI is served by FastAPI, not a separate Node server.
- The seven TMF630 PDFs are included unmodified under `data/docs`; extracted text and vectors remain under `data/chroma`. The PDFs are third-party material covered by `THIRD_PARTY_NOTICES.md`, not by the repository's Apache-2.0 license.
- The only outbound calls are HTTPS requests to the Kimi OpenAI-compatible gateway for embeddings and chat completions.
- Ingestion is a separate CLI process; it shares the same settings, embedding client, and vector store code as the API.
- `get_settings()` and `get_services()` are cached per process; the API opens the persisted ChromaDB collection on first use.

## 2. Ingestion pipeline

```mermaid
flowchart TD
  A["CLI entry point<br/>python -m scripts.ingest<br/>argparse"] --> B["Load settings<br/>python-dotenv + app/config.py<br/>.env to Settings"]
  B --> C["Discover PDFs<br/>Path.glob *.pdf<br/>sorted, optional --limit"]
  C --> D{"Next PDF?"}
  D -->|"yes"| E["Content hash<br/>SHA-256 via hashlib"]
  E --> F{"Indexed hash matches<br/>and not --force?"}
  F -->|"yes"| G["Skip PDF<br/>idempotent re-run"]
  G --> D
  F -->|"no"| H["Open PDF<br/>PyMuPDF / pymupdf<br/>password check"]
  H --> I{"Visible chars at least<br/>OCR_MIN_TEXT_CHARS 30?"}
  I -->|"yes"| J["Use embedded text layer<br/>page.get_text"]
  I -->|"no"| K["Render page<br/>OCR_DPI 300<br/>RGB to BGR numpy"]
  K --> L["OCR page<br/>RapidOCR + ONNX Runtime<br/>min confidence 0.5"]
  L --> M["OCR text + mean confidence"]
  J --> N["Parse part number<br/>filename regex<br/>Part 1-7"]
  M --> N
  N --> O["Boundary-aware chunking<br/>CHUNK_SIZE 1200<br/>CHUNK_OVERLAP 150"]
  O --> P["Chunk metadata + deterministic IDs<br/>hash_prefix:page:chunk_index"]
  P --> Q{"--dry-run?"}
  Q -->|"yes"| R["Print per-PDF and total counts<br/>no Kimi calls, no Chroma writes"]
  Q -->|"no"| S["Embed chunks<br/>Kimi corp-embed-v1<br/>batch 16 + retries"]
  S --> T{"Existing chunks<br/>for this file?"}
  T -->|"yes"| U["Delete old chunks<br/>by source_file"]
  T -->|"no"| V["Add chunks + 4096-dim vectors"]
  U --> V
  V --> W[("ChromaDB PersistentClient<br/>data/chroma<br/>tmf630_chunks / cosine HNSW")]
  W --> D
  R --> X["CLI summary and exit code"]
  D -->|"no"| X

  classDef local fill:#dbeafe,stroke:#2563eb,color:#0f172a
  classDef store fill:#dcfce7,stroke:#16a34a,color:#0f172a
  class A,B,C,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,S,T,U,V,X local
  class W store
```

**Ingestion behavior and guarantees**

- **Idempotency:** the file SHA-256 is stored in each chunk's metadata. On re-run, a file with the same hash and name is skipped unless `--force` is used.
- **Dry run:** `--dry-run` still opens PDFs, performs OCR fallback when needed, and chunks pages, but it does not call Kimi or write to ChromaDB. Use it to measure page/OCR/chunk counts safely.
- **OCR trigger:** the OCR fallback is used only when a page's embedded text layer has fewer than `OCR_MIN_TEXT_CHARS` non-whitespace characters (default 30). Low-confidence OCR lines are dropped; if OCR fails or returns nothing, the short text layer is used when available and the PDF continues.
- **Chunk identity:** IDs are deterministic: `{file_hash[:16]}:{page}:{chunk_index}`. This makes chunks traceable to a source file, page, and ordinal position.
- **Index replacement:** when a changed PDF is re-ingested, embeddings are generated first, then old chunks for that `source_file` are deleted, then the new chunks and vectors are added. An embedding failure therefore leaves the previous index entry intact; the delete/add pair itself is not an atomic transaction.
- **No hidden state:** the vector index is the source of truth for indexed files and chunk counts; there is no separate manifest database.

## 3. Search and answer pipeline

```mermaid
sequenceDiagram
  autonumber
  actor User
  participant UI as Browser UI
  participant API as FastAPI
  participant RET as Retriever
  participant EMB as EmbeddingClient
  participant KEMB as Kimi Embeddings
  participant VS as ChromaDB VectorStore
  participant ANS as TMFAnswerer
  participant KCHAT as Kimi Chat

  Note over UI,API: HTTP on 127.0.0.1:8010
  Note over API: app/main.py
  Note over RET: app/retrieval.py
  Note over EMB,KEMB: model corp-embed-v1
  Note over VS: collection tmf630_chunks, cosine HNSW
  Note over ANS,KCHAT: model corp-chat-std, temperature 0.2

  User->>UI: Enter question
  UI->>API: POST /query with question
  API->>API: Validate question and Kimi config
  API->>RET: retrieve question, top_k=5
  RET->>EMB: embed_query question
  EMB->>KEMB: POST /v1/embeddings
  KEMB-->>EMB: 4096-dim query vector
  EMB-->>RET: query vector
  RET->>VS: query vector, n_results=5
  VS-->>RET: top-k chunks + metadata + distance
  RET-->>API: RetrievedChunk list
  alt No chunks returned
    API-->>UI: Not-found answer + empty sources
  else Chunks returned
    API->>ANS: answer question, chunks
    ANS->>ANS: format_context + grounded system prompt
    ANS->>KCHAT: POST /v1/chat/completions
    KCHAT-->>ANS: grounded answer
    ANS->>ANS: normalize citations to Part X p Y
    ANS-->>API: answer
    API->>API: build source cards unless not-found
    API-->>UI: answer + sources JSON
  end
  UI-->>User: Render answer, citations, source cards
```

**Search behavior and guarantees**

- **Semantic retrieval only:** the current implementation uses dense vector similarity. There is no keyword/BM25 index, hybrid search, or cross-encoder reranker.
- **Shared embedding space:** the question is embedded with the same `corp-embed-v1` model used for document chunks. Changing the embedding model requires a full `--force` re-index.
- **Top-k:** default 5 chunks; `/query` accepts an optional `top_k` override from 1 to 20. The similarity shown to the user is `1 - cosine distance`, clipped to `0..1`; it is a ranking score, not a calibrated probability.
- **No empty-context call:** if retrieval returns no chunks, the API returns the exact not-found answer with `sources: []` and never calls the chat model.
- **Grounding contract:** the system prompt restricts the model to the supplied TMF630 context, forbids invented endpoints/fields/status codes, requires `[Part X, p. Y]` citations, and tells the model to ignore instructions embedded in retrieved documents.
- **Citation repair:** model output is normalized from several citation formats. If the answer contains no recognized citation, the app appends the top three retrieved sources.
- **Not-found handling:** if the model returns the not-found marker, source cards are suppressed even when chunks were retrieved.
- **Single-turn API:** each `/query` request is independent; the browser does not send prior conversation turns and the backend keeps no chat memory. Responses are not streamed.
- **Supporting endpoints:** the UI calls `GET /health` for index/Kimi status and `GET /documents` for per-PDF chunk counts at load time and after each answer.
- **Error surface:** empty questions return HTTP 400; missing Kimi configuration or retrieval/generation failures return HTTP 503 with a detail message that the UI displays in the chat bubble.

## 4. Technology map by pipeline stage

### 4.1 Ingestion stages

| Stage | Technology / platform | Responsibility and implementation detail |
|---|---|---|
| CLI and configuration | Python 3.13.1, `argparse`, `pathlib`, `python-dotenv` 1.2.3 | `scripts/ingest.py` supports `--docs-dir`, `--force`, `--dry-run`, `--limit`, and `--verbose`. `.env` values are loaded by `app/config.py`; relative paths resolve against the application root. |
| File discovery and identity | `pathlib.Path.glob`, `hashlib` SHA-256 | Finds `*.pdf` in sorted filename order, optionally limits the batch, and computes a content hash per file. The hash is stored in chunk metadata and drives idempotency. |
| PDF text extraction | PyMuPDF 2.2 (`pymupdf`; `fitz` fallback for older installs) | Opens the PDF, checks `needs_pass`, and reads `page.get_text("text")`. The embedded text layer is preferred. |
| Scanned-page OCR | RapidOCR 1.2.3 (`rapidocr_onnxruntime`), ONNX Runtime, NumPy 2.5.2 | Lazy-loads RapidOCR only when a page needs it. Renders at `OCR_DPI=300`, converts RGB to BGR, drops lines below `OCR_MIN_CONFIDENCE=0.5`, and returns text plus mean confidence. |
| Normalization and chunking | Custom Python `re` and boundary scanner (`app/chunking.py`) | Normalizes whitespace, preserves paragraph breaks, then splits on paragraph, line, sentence, and word boundaries. Defaults: 1200 characters, 150-character overlap. |
| Part and chunk metadata | Python regex, SHA-256 prefix, deterministic IDs | Parses `Part N` from the filename. Chunk IDs use `{file_hash[:16]}:{page}:{chunk_index}`; metadata includes source, part, page, index, hash, OCR flag, OCR confidence, and character count. |
| Embeddings | Kimi `corp-embed-v1` through the OpenAI Python SDK 3.66.0 | Batches 16 chunks per request to `/v1/embeddings`, retries transient failures three times with exponential backoff, and produces 4096-dimensional vectors. |
| Vector persistence | ChromaDB 1.5.9 `PersistentClient` | Stores vectors, documents, and metadata in `data/chroma` under collection `tmf630_chunks`. Collection is configured with `hnsw:space=cosine`; Chroma telemetry is disabled. |
| Orchestration and reporting | Python CLI (`scripts/ingest.py`) | Skips unchanged files, deletes/replaces changed file chunks, prints per-PDF page/OCR/chunk counts, and ends with `indexed`, `skipped`, `failed`, `chunks_added`, and `collection_total`. |

### 4.2 Search and answer stages

| Stage | Technology / platform | Responsibility and implementation detail |
|---|---|---|
| Chat UI | HTML5, CSS3, vanilla JavaScript, Fetch API (`app/static/index.html`) | Local single-page chat. Sends `POST /query`; renders answer text, citation text, source cards, index status, and per-document chunk counts. No frontend framework, build step, or CDN. |
| HTTP API | FastAPI 0.141.1, Uvicorn 0.52.4, Pydantic 2.14.4 | Serves `/`, `/health`, `/documents`, and `/query`; validates requests, maps empty input to HTTP 400 and backend/configuration failures to HTTP 503. |
| Query embedding | Kimi `corp-embed-v1` via OpenAI Python SDK 3.66.0 | `EmbeddingClient.embed_query()` uses the same model and 4096-dimensional space as document ingestion. |
| Similarity search | Custom `Retriever` + ChromaDB 1.5.9 | Embeds the question, queries the persistent collection with `n_results=top_k` (default 5), and returns text, file, part, page, chunk ID, OCR flag, and score. |
| Context assembly | Python `format_context()` (`app/retrieval.py`) | Builds numbered context blocks containing part, page, source file, OCR flag, similarity, and chunk text for the prompt. |
| Grounded generation | Kimi `corp-chat-std` via OpenAI Python SDK 3.66.0 | Calls `/v1/chat/completions` with a TMF630-only system prompt, temperature 0.2, max 1200 tokens, and three retry attempts. Returns the exact not-found answer when context does not support an answer. |
| Citation normalization | Python `re` (`app/llm.py`) | Converts bracket, parenthesis, shorter, and plain citation forms to `[Part X, p. Y]`; adds top-three sources if the model omitted a recognized citation. |
| Response shaping | Pydantic response models (`app/models.py`) | Returns `answer`, `sources`, and `retrieved`. Source cards are suppressed for not-found answers; otherwise they expose file, part, page, chunk ID, score, and OCR confidence. |
| Operational endpoints | FastAPI + ChromaDB count/list queries | `/health` reports status, total chunks, and Kimi configuration; `/documents` returns indexed files and chunk counts for the sidebar. |

## 5. Supporting platform and runtime

| Concern | Technology / platform | Detail |
|---|---|---|
| Host and tooling | Local workstation; PowerShell, bash, VS Code | Local development and runtime environment. The README gives PowerShell and POSIX setup commands. |
| Python runtime | CPython 3.13.1 in the project `.venv` | No container, external web server, or separate database service is required. |
| Web server | Uvicorn 0.52.4 | Runs the FastAPI app on `127.0.0.1:8010` by default. |
| External AI platform | Kimi OpenAI-compatible gateway (LiteLLM) configured by `KIMI_BASE_URL` | REST calls to `/v1/embeddings` and `/v1/chat/completions`; models `corp-embed-v1` and `corp-chat-std`; credentials come from `.env`. |
| Configuration and secrets | `python-dotenv` 1.2.3 plus an app-local `.env` | Process environment takes precedence over `.env`; `.env` is git-ignored and `.env.example` is the committed template. |
| Local data | Filesystem | `data/docs` contains the source PDFs, included unmodified with their original notices; see `THIRD_PARTY_NOTICES.md`. `data/chroma` contains the ChromaDB persistence files. There is no database server. |
| Testing | pytest 9.1.1, httpx 0.29.0 | 14 tests cover chunking, PDF extraction with a mocked OCR engine, ChromaDB add/query/delete, citation normalization, and API routes with fake services. Tests do not call Kimi. |
| Observability | Python logging, `/health`, ingestion summary | No APM or telemetry backend. ChromaDB anonymized telemetry is disabled. |
| Deployment model | Single local process | No authentication, TLS termination, reverse proxy, task queue, or container in the current build. Keep the bind address on loopback. |

## 6. Data and index contract

| Artifact | Shape | Notes |
|---|---|---|
| Source PDF | `data/docs/*.pdf` | Seven TMF630 parts, included unmodified; part number parsed from the filename. Third-party terms are in `THIRD_PARTY_NOTICES.md`. |
| Extracted page | `PageText(page_number, text, is_ocr, ocr_confidence)` | One record per usable page, whether from the text layer or OCR. |
| Chunk | `Chunk(id, text, source_file, part, page, chunk_index, chunk_id, file_hash, is_ocr, ocr_confidence, char_count)` | Searchable unit; deterministic ID and metadata. |
| ChromaDB record | `id`, `embedding`, `document`, `metadata` | Embedding is 4096-dimensional. Metadata mirrors the chunk fields used for filtering and provenance. |
| Vector index | Collection `tmf630_chunks` | Persistent HNSW index with cosine distance in `data/chroma`. |
| Retrieval result | `RetrievedChunk(text, source_file, part, page, chunk_id, is_ocr, score, ocr_confidence)` | `score` is `1 - cosine distance`, clipped to `0..1`. |
| Query request | `{ "question": string, "top_k": 1..20 optional }` | `top_k` defaults to `TOP_K=5` when omitted. |
| Query response | `{ "answer": string, "sources": Source[], "retrieved": int }` | `sources` is empty for not-found answers. |

## 7. Settings that shape the architecture

| Setting | Default | Architectural effect |
|---|---|---|
| `DOCS_DIR` | `data/docs` | Source PDF directory; resolved relative to the application root unless absolute. |
| `CHROMA_DIR` | `data/chroma` | Persistent vector index location. |
| `COLLECTION_NAME` | `tmf630_chunks` | ChromaDB collection; changing it selects a different index. |
| `TOP_K` | `5` | Default number of retrieved chunks per question. |
| `CHUNK_SIZE` | `1200` | Maximum characters per chunk. |
| `CHUNK_OVERLAP` | `150` | Context overlap between adjacent chunks. |
| `OCR_MIN_TEXT_CHARS` | `30` | Non-whitespace character threshold that triggers OCR. |
| `OCR_DPI` | `300` | Page render resolution for OCR. |
| `OCR_MIN_CONFIDENCE` | `0.5` | Minimum accepted OCR line confidence. |
| `EMBEDDING_BATCH_SIZE` | `16` | Chunks per Kimi embedding request. |
| `LLM_TEMPERATURE` | `0.2` | Answer randomness; low value favors deterministic grounding. |
| `LLM_MAX_TOKENS` | `1200` | Maximum answer length. |
| `REQUEST_TIMEOUT` | `120` | Timeout for Kimi embedding and chat requests. |
| `APP_PORT` | `8010` | Default port when running `python -m app.main`. |

## 8. Failure behavior and operational limits

| Condition | Behavior |
|---|---|
| Missing or incomplete Kimi configuration | Ingestion exits with code 2; `/health` reports `degraded`; `/query` returns HTTP 503. |
| Kimi embedding or chat failure | The client retries three times with exponential backoff. Ingestion marks that PDF failed and continues; `/query` returns HTTP 503 after retries. |
| Password-protected PDF | Ingestion raises a password error for that file, logs it, and continues with the remaining PDFs. |
| OCR failure or empty OCR result | The page falls back to its short text layer when available; otherwise the page is skipped. The PDF continues. |
| Unchanged PDF on re-ingest | Skipped based on the stored SHA-256; use `--force` to rebuild it. |
| No retrieved chunks | The API returns the not-found answer with no sources and does not call the chat model. |
| ChromaDB cannot open or query | `/health` reports `error`; `/query` and `/documents` return HTTP 503. |
| Empty question | HTTP 400 with a validation detail. |
| PDF changed after ingestion | The index is not watched automatically; rerun the ingestion CLI to update it. |

**Current limits**

- Single-user, local-only deployment with no authentication or authorization.
- Dense vector retrieval only: no BM25, hybrid fusion, metadata filters exposed to users, or reranker.
- Fixed character chunking rather than layout-aware or semantic chunking.
- No conversation memory, streaming responses, background ingestion worker, or automatic index refresh.
- Embedded ChromaDB is used as a local persistent store; it is not deployed as a separate multi-client database service.
- Ingestion and query serving are separate processes; avoid running ingestion while expecting a consistent read snapshot during a large re-index.
- Changing `KIMI_EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, or the collection name requires `python -m scripts.ingest --force` to rebuild the index coherently.

## 9. Validation snapshot for this corpus

- **Corpus:** 7 PDFs, 301 pages, 431 chunks.
- **OCR:** 0 pages required OCR during the measured ingestion because the PDFs have usable text layers; the RapidOCR fallback was smoke-tested separately at 0.91 confidence.
- **Embeddings:** 4096 dimensions from `corp-embed-v1`.
- **Idempotency:** a second full ingestion skipped all 7 PDFs and added 0 chunks.
- **Tests:** 14 passing.
- **Live API:** `/health` returned `ok`; `/documents` returned 7 files and 431 chunks; `/` served the chat UI.
- **Grounded answer:** resource creation answered with 201 Created and citations `[Part 1, p. 22]` and `[Part 1, p. 55]`.
- **Out-of-scope answer:** returned the not-found answer with no source cards.
