# AI Code Intelligence & Token Optimization Platform

## Project Overview

This project is an internal engineering platform designed to reduce unnecessary Large Language Model (LLM) token consumption during software development workflows.

Current AI coding assistants often send large portions of repositories to LLMs even for simple questions such as:

- "What does this function do?"
- "Where is this API used?"
- "Which modules depend on this service?"

This repeatedly consumes large amounts of tokens for information that already exists in the codebase.

The goal of this project is to extract repository knowledge once and reuse it repeatedly instead of repeatedly sending large context windows to models like Claude.

---

## Quick Start

Run the API locally against Docker-backed services, then use the Flutter app (or curl) to ingest and ask questions about a repository.

### Prerequisites

- **Python 3.11+**
- **Docker** and Docker Compose
- **Flutter 3.3+** (optional, for the UI)
- ~2 GB free disk for embedding/rerank models on first ingest

### Start the app

From the `repo-intelligence` directory.

```bash
# First-time setup
cp .env.example .env
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Terminal 1 — each session (services + API)
docker compose up -d
source .venv/bin/activate
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8002
```

```bash
# Terminal 2 — Flutter UI (optional)
cd flutter_app
flutter pub get
flutter run
```

```bash
# Stop infrastructure
docker compose down
```

`docker compose up -d` starts Postgres (`5432`), Neo4j (`7474`, `7687`), Qdrant (`6333`, `6334`), and Redis (`6379`). Wait until containers are healthy: `docker compose ps`.

| URL | Purpose |
|-----|---------|
| [http://localhost:8002/](http://localhost:8002/) | API root |
| [http://localhost:8002/docs](http://localhost:8002/docs) | OpenAPI / try endpoints |
| [http://localhost:8002/api/v1/health](http://localhost:8002/api/v1/health) | Health check |

**Flutter:** On **Connect**, set API base URL to `http://localhost:8002` and repo path to `sample_repo` (or an absolute path). Use **Index → Run ingest**, then **Ask**. On Android emulators use `http://10.0.2.2:8002` instead of `localhost`.

### Configuration

`.env` defaults match `docker-compose.yml`. Adjust only if you changed ports or credentials.

**Optional — LLM-backed answers and summaries**

| Variable | Purpose |
|----------|---------|
| `CURSOR_API_KEY` | `/ask` via Cursor SDK (default provider) |
| `OPENROUTER_API_KEY` | Index summaries and `/ask` fallback |
| `ASK_PROVIDER` | `cursor` (default), `auto`, `openrouter`, or `none` |

Retrieval-only answers work without any API keys; LLM keys are only needed when routing decides a model call is required (or when you toggle **Prefer LLM** in the UI).

Set `NEO4J_ENABLED=false`, `DATABASE_ENABLED=false`, or `REDIS_ENABLED=false` to run without those services (tests use this pattern).

### Try from the terminal

Ingest the bundled sample repo (parse, embed, and build the graph in one step):

```bash
curl -s -X POST http://localhost:8002/api/v1/ingest \
  -H 'Content-Type: application/json' \
  -d '{"repo_path":"sample_repo"}' | python3 -m json.tool
```

Ask a question:

```bash
curl -s -X POST http://localhost:8002/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Where is authentication handled?","repo_path":"sample_repo"}' \
  | python3 -m json.tool
```

Semantic search without LLM:

```bash
curl -s 'http://localhost:8002/api/v1/search?q=payment+retry&repo_path=sample_repo' \
  | python3 -m json.tool
```

### Run tests

Tests disable external services automatically (in-memory graph, no Postgres/Redis):

```bash
pytest
```

### Troubleshooting

| Symptom | Likely fix |
|---------|------------|
| `503` on ingest/search | Ensure `docker compose up -d` finished; Qdrant ready at `http://127.0.0.1:6333/readyz` |
| Database init warning on startup | Postgres not up yet, or set `DATABASE_ENABLED=false` |
| Slow first ingest | Sentence-transformers and rerank models download on first use |
| Flutter cannot reach API | Confirm URL/port; use `10.0.2.2:8002` on Android emulator |
| Neo4j auth errors | Match `NEO4J_*` in `.env` to `docker-compose.yml` (`neo4j` / `repo_intelligence`) |

---

## Problem Statement

LLMs provide high value for:

- code generation
- architecture reasoning
- debugging
- refactoring

However, many requests are retrieval problems rather than reasoning problems.

Examples:

### Low-value LLM usage

- explaining functions
- locating code usage
- finding dependencies
- summarizing modules
- onboarding questions

These should be answered without repeatedly sending large repository contexts.

---

## Solution

Build an AI-powered code intelligence layer that:

1. Understands a repository
2. Extracts structured knowledge
3. Creates semantic representations
4. Builds dependency relationships
5. Stores reusable summaries
6. Retrieves only relevant context
7. Calls LLMs only when required

---

## Main Objective

Reduce:

- token usage
- repeated context transmission
- API cost
- latency

Increase:

- developer productivity
- repository understanding
- onboarding speed
- context quality

---

## Core Architecture

Repository
↓
Parser + AST Analysis
↓
Metadata Extraction
↓
Embeddings Generation
↓
Vector Database
↓
Knowledge Graph
↓
Semantic Retrieval Engine
↓
Context Builder
↓
LLM (only when necessary)

---

## Core Features

### Repository Ingestion

Parse repository structure and extract:

- functions
- classes
- imports
- comments
- dependencies
- APIs

---

### Semantic Search

Allow developers to ask:

- "Where is authentication logic implemented?"
- "Find payment retry flow"
- "Which services use Redis?"

without scanning the repository manually.

---

### Dependency Graph

Build relationships between:

- modules
- services
- APIs
- functions
- classes

---

### Auto Documentation

Generate reusable summaries:

- function summaries
- module summaries
- architecture summaries

---

### Context Optimization Engine

Before calling an LLM:

- retrieve relevant information
- remove unnecessary files
- compress context
- rank relevance

---

### Smart LLM Invocation

Use LLM only for:

- code generation
- architecture decisions
- complex reasoning
- refactoring

Avoid LLM calls for:

- code lookup
- dependency tracing
- repeated explanations

---

## Technology Stack

### Backend

- Python
- FastAPI

### Parsing

- Tree-sitter (`TreeSitterParser`) — function/class/import extraction

### Graph

- Neo4j — call/import graphs via `POST /api/v1/graph/build` (`NEO4J_ENABLED=false` uses in-memory store for tests)

### Embeddings

- Sentence Transformers
- BGE models

### Vector database

- Qdrant

### Storage

- PostgreSQL

### Cache

- Redis

### Frontend

- Flutter (`flutter_app/`) — connect, ingest, and ask against the API

### Containerization

- Docker Compose — Postgres, Neo4j, Qdrant, Redis (API runs locally via uvicorn)

---

## Development Roadmap

### Phase 1

Repository parsing

Deliverables:

- AST extraction
- function metadata extraction
- repository scanning

---

### Phase 2

Embeddings + semantic search

Deliverables:

- vector generation
- semantic retrieval

---

### Phase 3

Knowledge graph

Deliverables:

- dependency graph
- relationship mapping

---

### Phase 4

Context optimization

Deliverables:

- relevance ranking
- context compression
- retrieval pipeline

---

### Phase 5

LLM integration

Deliverables:

- smart `/ask` routing (retrieval-first)
- Cursor SDK and OpenRouter providers
- optimized context passed to models only when needed

---

## Success Metrics

The project succeeds if:

- 70–80% of repository questions can be answered without an LLM
- token consumption decreases significantly
- unnecessary repository context transmission is reduced
- developers receive faster responses

---

## Non Goals

Do NOT build:

- a generic chatbot
- a multi-agent system
- autonomous coding agents initially
- model training pipelines
- fine-tuning infrastructure

---

## Guiding Principle

Extract repository knowledge once.
Reuse it many times.

Do not repeatedly pay for the same context.