# TMF630 RAG Chatbot

A local retrieval-augmented chatbot over the seven TMF630 REST API Design
Guidelines PDFs. It extracts text with PyMuPDF, falls back to RapidOCR for
scanned pages, embeds chunks with Kimi, stores them in ChromaDB, and answers
questions with citations to the exact part and page.

## Features

- Indexes all PDFs in `data/docs` without leaving the application folder.
- Uses the PDF text layer when available and OCR only for low-text pages.
- Persists embeddings in `data/chroma` with cosine similarity.
- Returns grounded answers with `[Part X, p. Y]` citations.
- Shows structured source cards in the local web UI.
- Skips unchanged PDFs on re-ingest (idempotent by content hash).

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the system context diagram, the
ingestion and search pipeline diagrams, and the technology map for each stage.

## Requirements

- Python 3.13 (validated with CPython 3.13.1).
- Git.
- A Kimi OpenAI-compatible endpoint and credentials.

## Get the code

```powershell
git clone https://github.com/vijaysagargit/application-tmf-chatbot.git
cd application-tmf-chatbot
```

The seven TMF630 PDFs are tracked in `data/docs`, so no separate download is
needed and `data/docs/SHA256SUMS.txt` can verify them. The `.env` file is
git-ignored and is created from `.env.example` in the setup step below; no
credentials are stored in the repository.

## Setup

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks the activation script, run this for the current terminal
only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### macOS or Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set at least:

```env
KIMI_BASE_URL=https://your-kimi-endpoint/v1
KIMI_API_KEY=your-key
KIMI_MODEL=corp-chat-std
KIMI_EMBEDDING_MODEL=corp-embed-v1
```

`KIMI_API_KEY` is a secret. Never commit `.env` or a real key. All non-secret
settings have sensible defaults; see `.env.example` and the configuration
table below.

## Ingest the PDFs

The seven TMF630 PDFs are included unmodified in `data/docs`. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution and
redistribution terms. The PDFs remain the property of TM Forum.

```powershell
# Extract and chunk only; no Kimi calls and no ChromaDB writes
python -m scripts.ingest --dry-run

# Full ingestion
python -m scripts.ingest

# Re-index even when a PDF hash is unchanged
python -m scripts.ingest --force

# Test with the first PDF only
python -m scripts.ingest --limit 1
```

The CLI prints page, OCR-page, and chunk counts per PDF, then a summary.

## Run the app

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Open `http://127.0.0.1:8010`.

API endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | App status, chunk count, Kimi configuration flag |
| `GET` | `/documents` | Indexed files and chunk counts |
| `POST` | `/query` | Ask a question |

Example query:

```powershell
curl.exe -X POST http://127.0.0.1:8010/query `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What status code should be returned after creating a resource?\"}"
```

On macOS or Linux, use `curl` instead of `curl.exe`.

## Project layout

```
application-tmf-chatbot/
├── app/
│   ├── main.py            FastAPI routes
│   ├── config.py          .env-backed settings
│   ├── pdf_loader.py      PyMuPDF + OCR fallback
│   ├── ocr.py             RapidOCR wrapper
│   ├── chunking.py        Chunking and part parsing
│   ├── embeddings.py      Kimi embeddings
│   ├── vector_store.py    ChromaDB persistence
│   ├── retrieval.py       Top-k retrieval and context formatting
│   ├── llm.py             Grounded Kimi answer generation
│   ├── models.py          Shared dataclasses and API models
│   └── static/index.html  Local chat UI
├── scripts/ingest.py      Ingestion CLI
├── tests/                 Unit tests
├── data/docs/             Seven TMF630 PDFs + SHA256SUMS.txt
├── data/chroma/           Created at runtime; git-ignored
├── ARCHITECTURE.md        System context, pipelines, technology map
├── THIRD_PARTY_NOTICES.md TMF Forum attribution and redistribution terms
├── LICENSE                Apache-2.0 for application code
├── NOTICE
├── .gitattributes
├── .gitignore
├── .env.example
├── requirements.txt
├── constitution.md
├── specs/feature.md
├── plan.md
└── tasks.md
```

## Configuration

| Key | Default | Purpose |
|-----|---------|---------|
| `KIMI_BASE_URL` | — (required) | OpenAI-compatible endpoint |
| `KIMI_API_KEY` | — (required secret) | API credential; never commit it |
| `KIMI_MODEL` | `corp-chat-std` | Chat completion model |
| `KIMI_EMBEDDING_MODEL` | `corp-embed-v1` | Embedding model |
| `DOCS_DIR` | `data/docs` | PDF source directory |
| `CHROMA_DIR` | `data/chroma` | ChromaDB persistence directory |
| `COLLECTION_NAME` | `tmf630_chunks` | ChromaDB collection |
| `TOP_K` | `5` | Retrieved chunks per question |
| `CHUNK_SIZE` | `1200` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `OCR_MIN_TEXT_CHARS` | `30` | OCR trigger threshold |
| `OCR_DPI` | `300` | Render resolution for OCR |
| `OCR_MIN_CONFIDENCE` | `0.5` | Minimum OCR line confidence |
| `EMBEDDING_BATCH_SIZE` | `16` | Chunks per embedding request |
| `LLM_TEMPERATURE` | `0.2` | Answer temperature |
| `LLM_MAX_TOKENS` | `1200` | Maximum answer length |
| `REQUEST_TIMEOUT` | `120` | Timeout for Kimi embedding and chat requests |
| `APP_PORT` | `8010` | Default port when running `python -m app.main` |

## Data licensing

The TMF630 PDFs under `data/docs` are third-party documents, not application
code. They are included unmodified and remain the property of TM Forum. Their
original copyright notices and legal sections are retained. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`data/docs/README.md`](data/docs/README.md). The repository's Apache-2.0
license does not apply to those PDFs.

## Security

This is a local-only application. It has no authentication, authorization, or
TLS and binds to `127.0.0.1` by default. Do not expose it to a public network
without adding those controls. Credentials live in `.env`; never commit that
file or a real `KIMI_API_KEY`. Rotate the key immediately if it is exposed.

## Testing

```powershell
python -m pytest -q
```

The tests do not call the real Kimi API. They cover chunking, PDF extraction
with a mocked OCR engine, ChromaDB add/query/delete, and the API routes with
fake services.

## Validation on this corpus

- Dry run: 7 PDFs, 301 pages, 431 chunks, 0 OCR-required pages.
- Full ingestion: 431 chunks stored in ChromaDB.
- Idempotent rerun: all 7 PDFs skipped, 0 chunks added.
- Unit tests: 14 passed.
- Live API: `/health` returned `ok`; `/documents` returned 7 files and 431
  chunks; `/` served the chat UI.
- OCR smoke test: RapidOCR recognized rendered text with 0.91 confidence.
- Grounded query: resource creation answered with 201 Created and citations
  `[Part 1, p. 22]` and `[Part 1, p. 55]`.
- Out-of-scope query: returned the not-found answer with no source cards.

## Troubleshooting

- **`Kimi configuration is incomplete`** — check `KIMI_BASE_URL`,
  `KIMI_API_KEY`, and `KIMI_EMBEDDING_MODEL` in `.env`.
- **`No PDFs found`** — confirm the PDFs are in `data/docs` or pass
  `--docs-dir`.
- **Part 1 has an `/Encrypt` marker** — it opens without a password in the
  current viewer and PyMuPDF handles it; if a future copy requires a password,
  ingestion logs the file and continues with the others.
- **OCR is slow on the first run** — RapidOCR loads ONNX models on first use.
  Only pages below the text threshold are rendered.
- **ChromaDB index looks stale** — run `python -m scripts.ingest --force`.

## License

The application code is licensed under the
[Apache License 2.0](LICENSE). The TMF630 PDFs are separate third-party
material; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
