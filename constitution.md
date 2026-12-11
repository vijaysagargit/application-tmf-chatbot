# Constitution — application-tmf-chatbot

## Purpose

`application-tmf-chatbot` is a local, retrieval-augmented chatbot for the
TMF630 REST API Design Guidelines (Parts 1–7). It ingests the PDFs stored in
`data/docs`, builds a persistent vector index, and answers questions with
citations back to the exact TMF630 part and page.

## Guiding principles

1. **Local-first and self-contained**
   All application code, configuration, specs, tests, data, and runtime output
   live under `application-tmf-chatbot`. The app must not depend on files in
   sibling project folders.

2. **Grounded answers only**
   The LLM answers only from retrieved TMF630 context. If the answer is not in
   the indexed documents, the app must say so instead of guessing.

3. **Every claim is traceable**
   Answers cite the source as `[Part X, p. Y]`. The API also returns structured
   source metadata: file name, part, page, chunk ID, similarity score, and
   whether the page required OCR.

4. **Deterministic, idempotent ingestion**
   Re-running ingestion must not create duplicate chunks. PDFs are identified by
   SHA-256 content hashes and can be re-indexed safely.

5. **Graceful OCR degradation**
   Pages with a usable text layer use PyMuPDF extraction. Only pages with too
   little text are rendered and sent to RapidOCR. OCR failures are logged and
   skipped without aborting the whole ingestion run.

6. **Secrets never live in source code**
   Kimi credentials are read from a local `.env` file. The `.env` file is
   git-ignored; `.env.example` documents the required keys.

7. **Small, composable modules**
   PDF extraction, OCR, chunking, embeddings, vector storage, retrieval, and
   answer generation are separate modules with narrow responsibilities.

8. **Validation before hand-off**
   Unit tests cover chunking, PDF extraction, vector storage, and the API.
   Ingestion is validated against the real seven TMF630 PDFs.
