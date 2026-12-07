# 🧠 AI-Powered RAG Microservices Platform — Python Edition

An all-Python rebuild of the original Spring Boot RAG platform using **FastAPI**. It keeps the same product behavior — intent routing, document ingestion, grounded retrieval, JWT auth, chat history, and a built-in dashboard — but runs as a lightweight Python service that deploys cleanly on Render's free tier.

> **🚀 Live demo:** [ai-powered-rag-microservices-platform.onrender.com](https://ai-powered-rag-microservices-platform.onrender.com)
>
> The free Render instance may take up to 50 seconds to wake after inactivity.

> No expired or scraped API keys are included. The app works immediately in **local grounded mode** (TF-IDF retrieval + extractive answers). Add your own fresh provider key or an OpenCode server URL to enable generative LLM answers.

[Live Demo](https://ai-powered-rag-microservices-platform.onrender.com) · [Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [API Reference](#-api-reference) · [Configuration](#-configuration) · [Deployment](#-deployment)

---

## 📌 Overview

- **Smart intent routing** — general questions go straight to the LLM; document questions are routed to retrieval only when similarity clears a floor.
- **No-key retrieval** — documents are chunked and searched locally with SQLite-backed TF-IDF (word + character n-grams). No embedding API key and no 90 MB model download.
- **Pluggable LLM router** — Groq, OpenAI, OpenRouter, Mistral, any OpenAI-compatible endpoint, or the **OpenCode agent API**, with retry + circuit-breaker fallback.
- **Works without keys** — if no live provider is configured, RAG answers are composed extractively from the best matching document sentences.
- **Concise, readable answers** - prompts cap answers at 70 words, provider output is normalized and hard-capped, and the dashboard renders basic Markdown (bold, lists, code) with source chips.
- **JWT auth** - register/login issue HS256 JWTs; passwords are hashed with PBKDF2-HMAC-SHA256.
- **Chat history + events** — conversations are persisted in SQLite; `document.ingested` and `query.processed` events are recorded and exposed at `/api/events` (Kafka replaced by a DB event log for single-service deploys).
- **Built-in dashboard** — the same chat / ingest / history UI concept, now in `app/static/index.html` with relative API URLs (works locally and deployed).

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎯 Intent classification | Regex + keyword rules first, semantic fallback (TF-IDF cosine floor 0.20 or ≥50% content-word coverage) |
| 📚 Document ingestion | Pasted text **and file uploads** (TXT/Markdown/PDF/DOCX/CSV/JSON/LOG via open-source pypdf + python-docx), 60-word chunking with overlap |
| 🔎 Vector retrieval | SQLite TF-IDF store, top-K context assembly with source scores |
| 🤖 LLM routing | OpenAI-compatible providers + OpenCode `/api/experimental/generate/text` + no-key DuckDuckGo/Wikipedia fallback for general questions |
| 🛡️ Resilience | 2 retries per provider + simple circuit breaker + local fallback |
| 🔐 JWT auth | Stateless tokens, `/api/me`, optional `REQUIRE_AUTH=true` |
| 💬 Conversation history | Per-`conversationId` history in SQLite |
| 🌐 REST API | Query, chat, ingest, retrieval test, classify test, providers, events |
| 🖥️ Web UI | Tabbed dashboard served by FastAPI at `/` |

---

## 🏗️ Architecture

```
Client / Dashboard
        │  REST
        ▼
┌──────────────────────────────┐
│ FastAPI app (app/main.py)    │
│  auth · ingest · query · chat│
└──────┬───────────────┬───────┘
       ▼               ▼
IntentClassifier   VectorStore (SQLite TF-IDF)
 rules + semantic  chunk → cosine → top-K
       │               │
       └──────┬────────┘
              ▼
        LlmRouterService
 generic/Groq/OpenRouter/Mistral/OpenAI/OpenCode
              │  on failure
              ▼
   local-extractive / local-fallback
```

The code is organized as cooperating Python services (`app/intent.py`, `app/vectorstore.py`, `app/llm.py`, `app/security.py`, `app/db.py`) composed into one deployable web service. That keeps the Render free-tier deploy simple while preserving clear boundaries you can split into separate services later.

---

## ⚡ Quick Start

### Prerequisites

- Python 3.12+ (3.13 also works)
- pip

### 1. Clone and install

```bash
git clone https://github.com/Tamilselvan-19/AI-Powered-RAG-Microservices-Platform.git
cd AI-Powered-RAG-Microservices-Platform
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) configure a live LLM

Copy `.env.example` values into your shell environment. **Use only your own fresh keys.**

Recommended free-tier option: create a Groq key at <https://console.groq.com>, then:

```bash
# PowerShell
$env:GROQ_API_KEY="gsk_..."
# bash
export GROQ_API_KEY="gsk_..."
```

Or use OpenCode locally (see [OpenCode API](#-opencode-agent-api)).

With no key set, the app still runs and answers document questions from retrieved context.

### 3. Run

```bash
python serve.py
# or: uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000>. Click **Load Sample Docs**, then ask: *“What is our refund policy?”*

### Docker

```bash
docker compose up --build
```

---

## 🌐 API Reference

### `POST /api/query`
Main entry point: classify → retrieve if needed → generate → save history → record event.

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is our refund policy?","conversationId":"conv-1"}'
```

```json
{
  "answer": "Our refund policy allows returns within 14 days of purchase...",
  "intentUsed": "RAG_QUERY",
  "providerUsed": "local-extractive",
  "fallbackTriggered": true,
  "conversationId": "conv-1",
  "sources": [{"sourceId": "refund-policy.txt", "score": 0.81, "excerpt": "..."}]
}
```

### `POST /api/chat`
Dashboard-friendly endpoint: `{ "message": "...", "conversationId": "..." }` → `{ "response", "intent", "provider", ... }`.

### `POST /api/ingest`

```bash
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"content":"Returns are accepted within 14 days...","sourceId":"refund-policy.txt"}'
```

### `POST /api/ingest/file` (multipart file upload)

```bash
curl -X POST http://localhost:8000/api/ingest/file \
  -F "file=@refund-policy.pdf" \
  -F "sourceId=refund-policy.pdf"
```

Supported: `.txt`, `.md`, `.markdown`, `.csv`, `.json`, `.log`, `.pdf` (pypdf), `.docx` (python-docx). `sourceId` is optional — the filename is used by default. Max size is controlled by `MAX_UPLOAD_MB` (default 10). The dashboard's **📎 Add Files** button uploads one or more files through this endpoint.

### Other endpoints

| Endpoint | Description |
|---|---|
| `POST /api/auth/register` / `POST /api/auth/login` | Issue JWT (`{token, accessToken, username}`) |
| `GET /api/me` | Current user from Bearer token |
| `GET /api/query/history/{conversationId}` | Conversation history |
| `GET /api/query/test-retrieval?query=...` | Raw retrieved context (plain text) |
| `GET /api/test/classify?query=...` | `RAG_QUERY` or `DIRECT_LLM` |
| `GET /api/documents` | Chunk counts per source |
| `GET /api/events` | Recent `document.ingested` / `query.processed` events |
| `GET /api/providers` | Configured live providers (names/models only, never keys) |
| `POST /api/demo/seed` | Load sample refund/support documents |
| `GET /api/health`, `GET /api/ping` | Health checks (`pong`) |

Request bodies also accept snake_case aliases (`source_id`, `conversation_id`) and shorthand fields (`message`/`question` for `query`).

---

## 🔑 Configuration

| Environment variable | Purpose |
|---|---|
| `JWT_SECRET` | HS256 signing secret (set a random 32+ char value in production) |
| `DATABASE_PATH` | SQLite file path (default `data/app.db`; Render uses `/tmp/ai-rag.db`) |
| `REQUIRE_AUTH` | `true` to require Bearer tokens for query/ingest/chat |
| `SEED_DEMO_DATA` | `true` to preload sample documents when the store is empty |
| `MAX_UPLOAD_MB` | Max uploaded file size for `/api/ingest/file` (default `10`) |
| `MAX_ANSWER_CHARS` | Hard cap for generated answers (default `700`) |
| `LLM_MAX_TOKENS` | Provider completion cap (default `512`) |
| `WEB_FALLBACK` | No-key DuckDuckGo/Wikipedia answers for general questions when no LLM provider is set (default `true`; set `false` or `DISABLE_WEB_FALLBACK=true` to turn off) |
| `ALLOWED_ORIGINS` | CORS origins (default `*` for the demo) |
| `LLM_PROVIDER_PRIORITY` | Provider order, e.g. `groq,openrouter,opencode` |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq (default model `openai/gpt-oss-20b`) |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | OpenAI (default `gpt-4o-mini`) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Google Gemini via its OpenAI-compatible endpoint (default `gemini-3.5-flash-lite`) |
| `SAMBANOVA_API_KEY`, `SAMBANOVA_MODEL` | SambaNova (default `Meta-Llama-3.1-8B-Instruct`) |
| `COHERE_API_KEY`, `COHERE_MODEL` | Cohere v2 chat (default `command-a-08-2025`) |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` | OpenRouter |
| `MISTRAL_API_KEY`, `MISTRAL_MODEL` | Mistral |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | Any other OpenAI-compatible endpoint |
| `OPENCODE_BASE_URL`, `OPENCODE_TOKEN`, `OPENCODE_MODEL_REF` | OpenCode agent API (below) |

Provider keys are read only from the environment — never commit them. If a key is expired/revoked, that provider fails fast and the router falls through to the next provider or local mode.

### 🤖 OpenCode agent API

The router can call a running OpenCode server using the stateless generation endpoint:

- `POST {OPENCODE_BASE_URL}/api/experimental/generate/text`
- Body: `{ "prompt": "...", "model": {"providerID": "...", "id": "..."} }` (model optional)
- Response text is read from `data.text`.

Local example:

```bash
opencode serve --port 4096
export OPENCODE_BASE_URL=http://localhost:4096
# optional: OPENCODE_MODEL_REF=openai/gpt-5-codex  (providerID/modelID)
```

Note: a deployed service cannot reach your laptop's OpenCode server. For public deploys, either host an authenticated OpenCode server reachable over HTTPS or set a normal provider key such as `GROQ_API_KEY`.

---

## 🚀 Deployment

### Render (included)

**Live deployment:** [https://ai-powered-rag-microservices-platform.onrender.com](https://ai-powered-rag-microservices-platform.onrender.com)

`render.yaml` defines a free Python web service:

- Build: `pip install -r requirements.txt`
- Start: `python serve.py`
- Health check: `/api/health`
- Seeds demo documents on first boot (`SEED_DEMO_DATA=true`)

Deploy via **New → Blueprint** and select this repository, or create a Web Service manually with the commands above. To enable generative answers, add `GROQ_API_KEY` (or another provider key) under the service's **Environment** tab — do not put keys in `render.yaml`.

> The free instance spins down when idle and its `/tmp` database resets on restart/redeploy. Ingest your documents again after a reset, or move to a paid plan with a persistent disk for durable storage.

### Docker

```bash
docker build -t ai-rag-platform .
docker run -p 8000:8000 -e GROQ_API_KEY=... ai-rag-platform
```

---

## 🧪 Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The suite has **70 tests** covering auth, text + file ingestion (TXT/Markdown/CSV/JSON/LOG/PDF/DOCX), retrieval, intent routing, chat history, chunking, upload limits, provider wiring (Groq/Gemini/OpenRouter/SambaNova/Cohere/OpenCode), no-key web fallback (DuckDuckGo/Wikipedia), provider-failure fallback, and answer-quality cases (concise output, Markdown cleanup, source ranking, missing-subpolicy refusal, camelCase/synonym retrieval, HTML/XSS input sanitization, prompt-injection/XSS handling, and history persistence).

### 30-case live evaluation

With the app running, run the varied end-to-end suite:

```bash
python scripts/eval_30.py --base-url http://127.0.0.1:8027
# deployed, expecting live Groq/Gemini answers:
python scripts/eval_30.py --base-url https://your-service.onrender.com --expect-live
```

It checks RAG facts, numeric answers, paraphrases, unknown questions, general knowledge, math, all seven upload parsers, upload guards, path traversal, validation, prompt injection, XSS reflection, sources, history, and auth. It writes a Markdown critique and JSON record under `reports/`.

---

## 📁 Project Structure

```
AI-Powered-RAG-Microservices-Platform/
├── app/
│   ├── main.py          # FastAPI app + routes (auth, ingest, query, chat)
│   ├── intent.py        # Intent classifier (rules + semantic fallback)
│   ├── vectorstore.py   # Chunking + SQLite TF-IDF search
│   ├── llm.py           # Provider router (Groq/OpenAI/OpenCode/local)
│   ├── file_ingest.py   # Upload text extraction (pypdf + python-docx)
│   ├── security.py      # PBKDF2 passwords + JWT
│   ├── db.py            # SQLite users/chunks/chat/events
│   ├── schemas.py       # Request models with aliases
│   └── static/index.html# Built-in dashboard
├── tests/
├── serve.py             # Production entry point (reads $PORT)
├── requirements.txt
├── render.yaml
├── Dockerfile
└── docker-compose.yml
```

The previous Java/Spring Boot implementation remains in git history.

---

## ⚠️ Disclaimer

Educational/demo project. SQLite storage, permissive default CORS, and public demo endpoints are not production hardening. Set `JWT_SECRET`, enable `REQUIRE_AUTH`, restrict `ALLOWED_ORIGINS`, and use persistent storage before handling sensitive data.

## 👤 Author

**Tamilselvan** — [@Tamilselvan-19](https://github.com/Tamilselvan-19)

<sub>Built with ❤️ using Python · FastAPI · SQLite · JWT · OpenCode-ready LLM routing</sub>
