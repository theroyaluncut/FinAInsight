# FinAInsight

An AI research assistant for investment analysts. It turns earnings transcripts, financial statements, news and internal notes into
**live-streamed summaries with sourced key metrics**, a **sentiment dashboard**, and a **cited chat assistant**. It enriches figures with market data
and has **role-based access**. Every AI output (summary, metric, sentiment tag, chat answer) can be rated or corrected by analysts, and that
feedback feeds the evaluation set.

> **Status:** end-to-end working with synthetic data. Read [What is and isn't validated](#what-is-and-isnt-validated) before relying on any number below.

## Quick start (Windows PowerShell or any shell)

```bash
python -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt     # Linux/macOS: .venv/bin/python
cp .env.example .env                                   # optional: set LLM_API_KEY, FINNHUB_API_KEY
python data/synthetic/generate.py                      # 311 synthetic documents + gold labels (deterministic)
cd backend && ../.venv/Scripts/python -m app.seed --summarize     # users + corpus, summarised offline in seconds
cd ../frontend && npm install && npm run build         # the API serves frontend/dist
cd ../backend && ../.venv/Scripts/python -m uvicorn app.main:app --port 8000      # open http://127.0.0.1:8000
```
For frontend development run `npm run dev` in `frontend/` (port 5173, proxies `/api` to 8000; demo-account shortcuts appear on the login page in this mode only).

Demo accounts (created by the seed; change them via `SEED_*_PASSWORD` before sharing the app):

| Role | Email | Password |
|---|---|---|
| admin | admin@finainsight.local | Admin!2026demo |
| analyst (all sectors) | analyst@finainsight.local | Analyst!2026demo |
| analyst (Technology + Healthcare only) | tech.analyst@finainsight.local | Analyst!2026demo |
| pm (read-only) | pm@finainsight.local | Pm!2026demo |

`make` targets exist for the common steps (`make test`, `make eval`, `make loadtest`, `make seed`); see the [Makefile](Makefile).

## What it does

| Requirement | Where |
|---|---|
| Document upload (TXT, HTML, PDF, CSV, MD) with drag-and-drop | Library page, `backend/app/ingest/` |
| Real-time summaries and key-metric extraction | Document page; progress streams over SSE (`/api/documents/{id}/events`) |
| Sentiment dashboard (sector mix, weekly heatmap and trend, per-company, extremes) | Sentiment page, `/api/sentiment/overview` |
| Conversational interface with citations (speaker and page for transcripts); declines when sources don't support an answer | Assistant page, `backend/app/services/{retrieval,chat}.py` |
| **Hybrid search** (keyword + semantic) over transcripts and other documents | Search page, `GET /api/search`, [Hybrid search](#hybrid-search) |
| Live market enrichment (quote, 1-year history, reported vs live P/E) | Document and Market pages, `backend/app/market/` |
| Sector and date filters, shared across Library, Sentiment and Assistant | `FilterBar`, stored in `localStorage` |
| Secure authentication and RBAC | JWT access/refresh, bcrypt, login throttling, roles + per-user sector entitlements, audit log |
| **User feedback on generated output** | `FeedbackControl` on every summary, metric, sentiment tag and chat answer: thumbs, 1-5 rating, issue tags, comment, and **metric/sentiment corrections** that override the shown value. Admin inbox with quality trends and a gold-case export |
| Performance under load | Sync endpoints on a threadpool, SQLite WAL, background summarisation, TTL-cached market data, SSE streaming. See [load test](#load-test) |
| Proprietary content not shared externally | See [Privacy model](#privacy-model) |

## Architecture

```
React SPA (Vite, TS, Recharts) ── HTTPS + JWT ──> FastAPI ──> SQLAlchemy / SQLite (WAL)
                                                    ├─ ingest: parse -> normalise -> entities -> sentiment -> chunk
                                                    ├─ summariser (map-reduce for long docs, content-hash cache, SSE progress)
                                                    ├─ retrieval: hybrid = own BM25 + ChromaDB vectors, fused; filters, company/recency boosts, relevance gate
                                                    ├─ chat: RAG with citations, streaming
                                                    ├─ market: Finnhub | Yahoo | simulated, behind one interface + TTL cache
                                                    └─ llm: OpenAI | offline extractive, behind one interface + policy gate
```

- **LLM layer** (`backend/app/llm/`): `LLMProvider` interface. `OpenAIProvider` uses the OpenAI SDK (any OpenAI Chat Completions-compatible
  endpoint via `OPENAI_CHAT_BASE_URL`) with structured outputs (JSON schema, strict mode), `gpt-4o` for summaries and chat and `gpt-4o-mini`
  for sentiment. A refusal or truncation falls back to the offline engine rather than failing. `ExtractiveProvider` is a rule-based engine
  that needs no key; the whole app and test suite run on it.
- **Choosing the engine:** `LLM_PROVIDER=auto` uses OpenAI when `LLM_API_KEY` is set, otherwise the offline engine. The sidebar and every summary
  show which engine produced it.
- **Feedback loop:** feedback rows record the provider, model and prompt version. `GET /api/admin/feedback/export` emits gold cases,
  and `eval/run_eval.py` reports the real-user positive rate and re-checks analyst corrections.

## Hybrid search

Keyword (BM25) and semantic (ChromaDB vector) rankings are combined for both the **Search** page (`GET /api/search?q=...&mode=hybrid|keyword|semantic`) and the chat assistant.

**Chunking** (`backend/app/ingest/transcript.py`). Earnings-call transcripts are split by who is speaking, not by a fixed window:
the cover-page speaker roster and the moderator's introductions identify each analyst and their firm; moderator turns are dropped;
Q&A is grouped into question-and-answer exchanges; passages are packed from whole sentences to about 1,500 characters (about 350 tokens) with one sentence of overlap.
Each chunk keeps its section, speakers, analyst and firm, and PDF page range, and carries a one-line context header ("HDFC Bank Q1 FY27 call, Q&A, question from X (Firm), answered by Y")
used for both indexing and embedding. Documents that are not speaker-labelled use the paragraph chunker. PDFs have running headers and footers stripped.

**Embeddings.** `text-embedding-3-small` (OpenAI-compatible; set `LLM_API_KEY`, and `EMBEDDING_BASE_URL` for Azure or a gateway) is used for `public` and `synthetic` documents.
`confidential` documents (the upload default) stay on a **local** all-MiniLM-L6-v2 model (ONNX, no network) unless `ALLOW_EXTERNAL_CONFIDENTIAL=true`, so proprietary text is never sent out.
MiniLM reads about 256 tokens, so long chunks are embedded as several overlapping child passages and a chunk scores as its best child. Each embedder has its own Chroma collection (cosine);
Chroma stores vectors, ids and metadata only, and SQLite stays the source of truth for text. Without the model file the system falls back to a flagged, non-semantic hashing embedder.

**Fusion.** Keyword score (BM25 with company-mention and recency boosts) and semantic similarity are each normalised to the best hit and blended (`HYBRID_FUSION=weighted`, `HYBRID_KEYWORD_SHARE=0.5`);
`HYBRID_FUSION=rrf` switches to reciprocal-rank fusion. Sector, date and document filters are applied in Chroma and re-checked against the database, so access control never depends on the vector store.
If semantic search fails, results degrade to keyword and say so. A relevance gate (enough shared topic words, or similarity above the embedder's threshold) lets the assistant decline off-topic questions.

```bash
cd backend
python -m app.embeddings.fetch          # one-off: download the local MiniLM model (verifies TLS; uses the OS trust store if `truststore` is installed)
python -m app.vector --rebuild          # (re)index every document; --missing indexes only what is absent
python -m app.seed --reset --summarize --index
python ../eval/retrieval_eval.py --embedder local --set all     # compare keyword, semantic and hybrid
```

Uploads are indexed in the background. Admins can see index status at `GET /api/admin/search/status` and rebuild with `POST /api/admin/search/reindex`.

**Measured on the sample HDFC Bank Q1 FY27 call** (`data/samples/`, 46 chunks, local MiniLM; `eval/retrieval_eval.py`). These are small, hand-written question sets on a single document, so treat them as a sanity check, not a benchmark.

| Set | Mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| Dev (21 questions; used to choose the settings) | keyword | 52% | 71% | 81% | 0.63 |
| | semantic | 57% | 62% | 67% | 0.60 |
| | **hybrid (weighted)** | 57% | 76% | 86% | 0.67 |
| Held-out (13 questions, run once after tuning) | keyword | 54% | 77% | 85% | 0.66 |
| | semantic | 62% | 77% | 85% | 0.69 |
| | **hybrid (weighted)** | 54% | 77% | 92% | 0.69 |

Hybrid clearly beats either mode alone on the dev set, but on the held-out set the three are within noise (13 questions is about one question per 8 points) and RRF scored about the same as the weighted blend (MRR 0.71 vs 0.69).
The relevance gate declined all 6 off-topic questions and kept 20 of 21 (dev) and 13 of 13 (held-out) in-scope ones.
The `text-embedding-3-small` path is implemented and unit-tested against a mocked API, but it has **not** been run against the real service (no key was available), so the numbers above are for the local model only.

## Privacy model

- Every document has a `classification` (`synthetic`, `public`, `confidential`; uploads default to `confidential`).
- The **policy gate** (`backend/app/core/policy.py`) forces `confidential` documents onto the offline engine unless `ALLOW_EXTERNAL_CONFIDENTIAL=true`.
  A summary shows a "Kept in-house" badge when this happened. Multi-document chat is downgraded if any retrieved document is confidential.
- Market-data providers only ever receive ticker symbols.
- The audit log records who did what (including every LLM call: provider, model, document id) but **never document or chat text**. Feedback comments are visible to their author and admins only.
- This build only ships **synthetic** data. Before using real proprietary material with an external model you need an enterprise data-handling
  agreement with the provider (or a self-hosted model behind the same interface). The gate is a safeguard, not a legal assurance.

## Testing and validation

```bash
cd backend && ../.venv/Scripts/python -m pytest -q          # 110 tests: RBAC matrix, ingest, transcript chunking, hybrid search, embeddings, policy gate, chat, feedback, market
cd frontend && npm run lint && npm test && npm run build   # ESLint, Vitest (12 tests), type-check + production build
python eval/run_eval.py --provider extractive               # accuracy vs gold labels; add --provider openai --llm-judge with an API key
python usertest/analyze.py --demo                           # user-study analysis (see usertest/PROTOCOL.md)
locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 60s
```

### What is and isn't validated

| Target from the brief | Status |
|---|---|
| Summary accuracy >= 85% | **Harness built and passing on the offline engine: 96.8%** (metric accuracy 100%, key-fact recall 90.4%, faithfulness 100%) on 311 synthetic documents. **Caution:** the synthetic generator and the offline extractor were developed together, so this overstates real-world accuracy. It proves the pipeline, not production accuracy. The **OpenAI engine has not been run** (no API key was available while building). Run `eval/run_eval.py --provider openai --llm-judge` and have analysts spot-check before quoting any figure. |
| Sentiment | 72.3% label agreement overall for the lexicon baseline (news 89%, transcripts 55%, notes 65%). Weak on transcripts; the OpenAI (`gpt-4o-mini`) tagger is the intended production path. |
| >= 40% reduction in report-prep time | **Not measured.** It needs real participants. `usertest/` has the protocol, matched tasks, survey, a counterbalancing helper and an analysis script (paired reduction with bootstrap CI, blind-scored quality guard, SUS, in-product feedback). `--demo` output is fake data for illustration only. |
| Performance under load | Measured, below. |

### Load test

Locust, 50 concurrent virtual analysts (library, document view, sentiment, chat, upload+summary), 60 s, one local uvicorn worker, SQLite, offline engine:
~40 req/s, **0 failures**. p95: library 110 ms, sentiment overview 62 ms, document summary 16 ms, chat first byte 62 ms, upload-to-summary-ready 370 ms. (Login is ~280 ms because of bcrypt cost 12, by design.)
These are local numbers on the offline engine. With OpenAI, summary and chat latency is dominated by the model call and must be re-measured.

## Known limitations

- **Market data:** the default sources are free (Finnhub free tier or keyless Yahoo) with a flagged simulated fallback. Fictional synthetic tickers always use the simulated feed. A production deployment needs a licensed feed (Bloomberg, Refinitiv/LSEG) implemented behind `MarketDataProvider`.
- **Hybrid search** is evaluated on one transcript with small hand-written question sets (see above). Transcript-aware chunking needs a speaker-labelled layout like the HDFC sample; other layouts use the paragraph chunker. Embeddings are in a local on-disk Chroma folder (single node). Documents uploaded as `confidential` use the weaker local MiniLM model unless you reclassify them. **Entity recognition is rule-based**, not spaCy.
- SQLite is fine for a single node and the load tested here; use PostgreSQL (change `DATABASE_URL`) for several workers or hosts. The SSE progress bus and login throttle are in-process, so run one worker or move them to Redis when scaling out.
- Accounts are seeded or created by an admin; there is no self-service sign-up, password reset or SSO.
- Production start-up refuses insecure defaults: set `ENVIRONMENT=production`, a long `SECRET_KEY` and your own seed passwords, and serve over HTTPS.

## Layout

```
backend/    FastAPI app (api/, core/, ingest/, llm/, market/, services/, db/) and tests
frontend/   Vite + React + TS app and Vitest tests
data/       synthetic generator and companies
eval/       accuracy harness
loadtest/   Locust file
usertest/   user-study protocol, templates and analysis
```
