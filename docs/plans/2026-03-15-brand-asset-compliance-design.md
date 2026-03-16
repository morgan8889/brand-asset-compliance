# Brand Asset Compliance Service — Design Document

**Date:** 2026-03-15
**Status:** Approved

---

## Overview

A reusable REST API service that evaluates marketing assets against compliance guidelines (e.g. Apple Pay Marketing Guidelines). Designed to integrate with AI chat interfaces, web applications, and enterprise platforms.

Core design principle: **three explicit, swappable layers** so that as LLM capabilities improve, individual layers can be replaced or removed without changing the API contract or data model.

---

## Architecture

### High-Level

```
┌──────────────────────────────────────────────────────────┐
│                   REST API  (FastAPI)                    │
│  POST /guidelines   POST /evaluate   GET /reports        │
│  GET /jobs/{id}     (async job status polling)           │
└──────┬───────────────────────────────────────────────────┘
       │ all operations enqueued as async jobs
       ▼
┌──────────────┐
│  JOB QUEUE   │  SAQ backed by PostgreSQL
└──────┬───────┘
       │
  ┌────▼───────────────────────────────────────────────┐
  │  WORKERS                                           │
  │                                                    │
  │  Ingestion Worker   ← fetch URL / parse PDF        │
  │  Extraction Worker  ← LLM → structured rules       │
  │  Evaluation Worker  ← RAG retrieval + LLM scoring  │
  └────┬───────────────────────────────────────────────┘
       │
┌──────▼─────────────────────────────────────────────────┐
│                    STORAGE                              │
│   PostgreSQL 16                                         │
│   ├── structured tables (guidelines, rules, reports)    │
│   └── pgvector extension (rule embeddings for RAG)      │
└────────────────────────────────────────────────────────┘
```

### Workflow: Adding a Guideline Source

1. `POST /guidelines` with `{ source_type: "url" | "pdf", source_url | file }` → returns `job_id` immediately
2. Ingestion Worker: fetches/parses source, chunks content
3. Extraction Worker: LLM reads chunks, produces structured `Rule` objects, stored in PostgreSQL + pgvector
4. Guideline `status` → `ready`; new `GuidelineVersion` record created

### Workflow: Evaluating an Asset

1. `POST /evaluate` with asset + guideline IDs → returns `job_id` immediately
2. Evaluation Worker: RAG retrieval finds relevant rules, LLM scores asset, builds `AuditReport`
3. `GET /jobs/{id}` to poll; `GET /reports/{id}` to retrieve completed report

---

## Swappable Layer Interfaces

```python
class IngestionLayer(ABC):
    """Fetches source content and returns chunks. Always needed."""
    async def ingest(self, source: GuidelineSource) -> list[Chunk]: ...

class ExtractionLayer(ABC):
    """Extracts structured rules from chunks. Removable when LLMs can skip this step."""
    async def extract_rules(self, chunks: list[Chunk], source: GuidelineSource) -> list[Rule]: ...

class EvaluationLayer(ABC):
    """Evaluates an asset against rules. Replaceable strategy."""
    async def evaluate(self, asset: Asset, rules: list[Rule]) -> AuditReport: ...
```

**v1 concrete implementations:**
- `WebIngestionLayer` — `httpx` + `BeautifulSoup`
- `PDFIngestionLayer` — `pymupdf`
- `LLMExtractionLayer` — Claude API with structured JSON output
- `RAGEvaluationLayer` — pgvector retrieval + Claude API scoring

Swapping a layer requires a new concrete class and a config change. No API changes, no data migration.

---

## Data Models

### GuidelineSource
```
id              UUID PK
name            text
source_type     enum: url | pdf
source_url      text (nullable for PDF)
current_version UUID FK → GuidelineVersion
created_at      timestamp
```

### GuidelineVersion
```
id              UUID PK
guideline_id    UUID FK → GuidelineSource
version_number  integer (auto-increment per guideline)
snapshot_hash   text (content hash for change detection)
rule_count      integer
created_at      timestamp
```

### Rule
```
id              UUID PK
version_id      UUID FK → GuidelineVersion
category        text (e.g. button_usage, copy, color, spacing)
rule_text       text
severity        enum: required | recommended
source_excerpt  text
embedding       vector(1536)  -- pgvector column
```

### EvaluationJob
```
id              UUID PK
asset_type      enum: text | image | html | url
asset_content   text | base64 | url
guideline_ids   UUID[]
context         text (optional, e.g. "checkout page, mobile")
version_ids     UUID[]  -- guideline versions pinned at evaluation time
status          enum: pending | running | complete | failed
created_at      timestamp
completed_at    timestamp
```

### AuditReport
```
id              UUID PK
job_id          UUID FK → EvaluationJob
overall_score   integer (0-100)
verdict         enum: compliant | non_compliant | warning
summary         text
findings        JSONB
created_at      timestamp
```

### Finding (embedded in AuditReport.findings JSONB)
```json
{
  "rule_id": "uuid",
  "rule_text": "string",
  "status": "pass | fail | warning",
  "explanation": "string",
  "suggestion": "string",
  "severity": "required | recommended",
  "guideline_reference": "string"
}
```

---

## API Contract

| Method | Path | Description |
|--------|------|-------------|
| POST | `/guidelines` | Register a new guideline source (URL or PDF upload) |
| GET | `/guidelines` | List all guideline sources |
| GET | `/guidelines/{id}` | Get guideline source with version history |
| POST | `/guidelines/{id}/sync` | Trigger re-sync of a guideline source |
| POST | `/evaluate` | Submit an asset for compliance evaluation |
| GET | `/jobs/{id}` | Poll async job status |
| GET | `/reports/{id}` | Retrieve completed audit report |
| GET | `/reports` | List reports (filterable by guideline, verdict, date) |

All responses follow a consistent envelope:
```json
{
  "data": { ... },
  "meta": { "job_id": "uuid" }
}
```

Errors use RFC 9457 Problem Details format.

---

## Project Structure

```
brand-asset-compliance/
├── src/
│   └── compliance/
│       ├── api/
│       │   ├── __init__.py
│       │   ├── guidelines.py
│       │   ├── evaluate.py
│       │   ├── jobs.py
│       │   └── reports.py
│       ├── layers/
│       │   ├── base.py           # ABC definitions
│       │   ├── ingestion/
│       │   │   ├── web.py        # WebIngestionLayer
│       │   │   └── pdf.py        # PDFIngestionLayer
│       │   ├── extraction/
│       │   │   └── llm.py        # LLMExtractionLayer
│       │   └── evaluation/
│       │       └── rag.py        # RAGEvaluationLayer
│       ├── models/
│       │   ├── db.py             # SQLAlchemy ORM models
│       │   └── schemas.py        # Pydantic request/response schemas
│       ├── storage/
│       │   ├── database.py       # PostgreSQL connection + migrations
│       │   └── vectors.py        # pgvector query helpers
│       ├── workers/
│       │   ├── queue.py          # SAQ queue configuration
│       │   ├── ingestion.py      # Ingestion job handlers
│       │   ├── extraction.py     # Extraction job handlers
│       │   └── evaluation.py     # Evaluation job handlers
│       └── config.py             # Pydantic Settings (env-driven)
├── tests/
│   ├── unit/
│   │   ├── test_layers/
│   │   └── test_models/
│   └── integration/
│       ├── test_guidelines_api.py
│       └── test_evaluate_api.py
├── docs/
│   └── plans/
│       └── 2026-03-15-brand-asset-compliance-design.md
├── pyproject.toml
├── docker-compose.yml            # PostgreSQL 16 with pgvector
└── .env.example
```

---

## Tech Stack

| Concern | Choice | Reason |
|---------|--------|--------|
| Runtime | Python 3.12 / uv | AI ecosystem, project standard |
| API | FastAPI | Async-native, OpenAPI docs |
| LLM | Anthropic Claude API | Structured output, vision support |
| Job queue | SAQ | Async-native, PostgreSQL backend |
| Database | PostgreSQL 16 | Single service for all storage |
| Vectors | pgvector extension | No separate vector DB needed |
| ORM | SQLAlchemy 2.x async | Type-safe, migration support (Alembic) |
| PDF parsing | pymupdf | Fast, accurate |
| Web scraping | httpx + BeautifulSoup | Async-friendly |
| Testing | pytest + anyio | Project standard |
| Formatting | ruff | Project standard |
| Type checking | pyright | Project standard |

---

## Local Dev Setup

```bash
# Start PostgreSQL with pgvector
docker-compose up -d

# Install dependencies
uv sync

# Run database migrations
uv run alembic upgrade head

# Start API server
uv run uvicorn compliance.api:app --reload

# Start SAQ worker (separate terminal)
uv run saq compliance.workers.queue.settings
```

`docker-compose.yml` runs a single `ankane/pgvector:v0.5.1` image (PostgreSQL 16 + pgvector pre-installed).

---

## Future-Proofing Notes

As LLM capabilities improve:

1. **Remove ExtractionLayer**: When a capable LLM can evaluate directly against raw guideline text, skip rule extraction entirely. The `RawDocEvaluationLayer` reads chunked source content directly — no rule store queries.

2. **Remove IngestionLayer preprocessing**: When LLMs accept long documents natively (or multimodal PDFs), chunking/parsing logic can be removed or simplified.

3. **Both layers still present as no-ops**: The ABC interfaces remain so the pipeline contract is stable. Concrete implementations just become passthroughs.

The rule store remains valuable for audit reproducibility and versioning even if not used for evaluation — so it is not removed, just bypassed.

---

## Error Handling

- All worker jobs catch exceptions, update `EvaluationJob.status = "failed"`, and store error detail
- API never blocks on LLM calls — all go through job queue
- Ingestion failures (404, invalid PDF) surface as job failure with actionable message
- LLM API errors retry with exponential backoff (3 attempts), then fail job
- Pydantic validation errors on API requests return 422 with field-level details

---

## Testing Strategy

- **Unit tests**: Each layer implementation tested with mocked LLM/HTTP clients
- **Integration tests**: Full pipeline against a test PostgreSQL instance (testcontainers)
- **Contract tests**: Validate all API response shapes against Pydantic schemas
- Minimum 70% coverage on new code per project standard
