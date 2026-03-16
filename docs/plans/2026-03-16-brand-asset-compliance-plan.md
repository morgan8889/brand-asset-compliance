# Brand Asset Compliance Service Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a REST API service that evaluates marketing assets against compliance guidelines using three swappable LLM pipeline layers.

**Architecture:** FastAPI + PostgreSQL. Async job queue via PostgreSQL polling (SELECT FOR UPDATE SKIP LOCKED). Three ABC layers (ingestion → extraction → evaluation) with v1 concrete implementations. pgvector for semantic rule retrieval. sentence-transformers for local embeddings (no external embedding API).

**Tech Stack:** Python 3.12, uv, FastAPI, SQLAlchemy 2.x async, asyncpg, pgvector, Alembic, Anthropic Claude API, sentence-transformers, httpx, BeautifulSoup4, pymupdf, pytest, anyio, ruff, pyright

> **Note on job queue:** The design referenced SAQ, but SAQ requires Redis. We use a PostgreSQL-native polling queue (SELECT FOR UPDATE SKIP LOCKED) — no Redis, no extra library, no surprises.

---

## Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `src/compliance/__init__.py` (and all `__init__.py` stubs)

**Step 1: Create `pyproject.toml`**

```toml
[project]
name = "brand-asset-compliance"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.34",
    "sqlalchemy[asyncio]>=2.0",
    "alembic>=1.14",
    "asyncpg>=0.30",
    "pgvector>=0.3",
    "anthropic>=0.44",
    "httpx>=0.28",
    "beautifulsoup4>=4.13",
    "pymupdf>=1.25",
    "sentence-transformers>=3.4",
    "pydantic-settings>=2.8",
    "python-multipart>=0.0.20",
]

[project.scripts]
compliance-api = "compliance.main:run"
compliance-worker = "compliance.workers.main:run"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/compliance"]

[tool.uv]
dev-dependencies = [
    "pytest>=8",
    "anyio[trio]>=4",
    "pytest-anyio>=0.0.0",
    "httpx>=0.28",
    "testcontainers[postgres]>=4",
    "ruff>=0.9",
    "pyright>=1.1",
    "coverage[toml]>=7",
]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.coverage.run]
source = ["src"]
omit = ["tests/*"]

[tool.ruff]
line-length = 88
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "UP"]

[tool.pyright]
pythonVersion = "3.12"
include = ["src", "tests"]
strict = true
```

**Step 2: Create `docker-compose.yml`**

```yaml
services:
  postgres:
    image: ankane/pgvector:v0.5.1
    environment:
      POSTGRES_USER: compliance
      POSTGRES_PASSWORD: compliance
      POSTGRES_DB: compliance
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data

volumes:
  pgdata:
```

**Step 3: Create `.env.example`**

```
DATABASE_URL=postgresql+asyncpg://compliance:compliance@localhost:5432/compliance
ANTHROPIC_API_KEY=sk-ant-...
CLAUDE_MODEL=claude-sonnet-4-6
EMBEDDING_MODEL=all-MiniLM-L6-v2
LOG_LEVEL=INFO
```

**Step 4: Create package directory structure**

```bash
mkdir -p src/compliance/{api,layers/{ingestion,extraction,evaluation},models,storage,workers}
mkdir -p tests/{unit/{test_layers,test_models,test_storage},integration}
touch src/compliance/__init__.py
touch src/compliance/{api,layers,models,storage,workers}/__init__.py
touch src/compliance/layers/{ingestion,extraction,evaluation}/__init__.py
touch tests/__init__.py tests/unit/__init__.py tests/integration/__init__.py
touch tests/unit/{test_layers,test_models,test_storage}/__init__.py
```

**Step 5: Install dependencies**

```bash
uv sync
```

Expected: Dependencies install without error.

**Step 6: Commit**

```bash
git add .
git commit -m "chore: scaffold project structure and dependencies"
```

---

## Task 2: Config

**Files:**
- Create: `src/compliance/config.py`
- Create: `tests/unit/test_config.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_config.py
import pytest
from pydantic import ValidationError


def test_config_requires_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from importlib import reload
    import compliance.config as cfg_mod
    with pytest.raises((ValidationError, Exception)):
        reload(cfg_mod)


def test_config_loads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://u:p@localhost/db")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    from compliance.config import Settings
    s = Settings()
    assert s.database_url == "postgresql+asyncpg://u:p@localhost/db"
    assert s.anthropic_api_key == "sk-ant-test"
    assert s.claude_model == "claude-sonnet-4-6"
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: `ModuleNotFoundError: No module named 'compliance.config'`

**Step 3: Implement `src/compliance/config.py`**

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    database_url: str
    anthropic_api_key: str
    claude_model: str = "claude-sonnet-4-6"
    embedding_model: str = "all-MiniLM-L6-v2"
    log_level: str = "INFO"
    worker_poll_interval: float = 1.0
    worker_max_retries: int = 3


settings = Settings()
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: PASS (2 tests)

**Step 5: Commit**

```bash
git add src/compliance/config.py tests/unit/test_config.py
git commit -m "feat: add Pydantic Settings config"
```

---

## Task 3: Database Models

**Files:**
- Create: `src/compliance/models/db.py`
- Create: `tests/unit/test_models/test_db.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_models/test_db.py
import uuid
from compliance.models.db import (
    GuidelineSource,
    GuidelineVersion,
    Rule,
    Job,
    AuditReport,
    SourceType,
    JobStatus,
    Verdict,
    Severity,
)


def test_guideline_source_has_required_columns() -> None:
    cols = {c.name for c in GuidelineSource.__table__.columns}
    assert {"id", "name", "source_type", "source_url", "current_version_id", "created_at"} <= cols


def test_rule_has_embedding_column() -> None:
    cols = {c.name for c in Rule.__table__.columns}
    assert "embedding" in cols


def test_job_status_enum_values() -> None:
    assert set(JobStatus) == {"pending", "running", "complete", "failed"}


def test_verdict_enum_values() -> None:
    assert set(Verdict) == {"compliant", "non_compliant", "warning"}
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_models/test_db.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/models/db.py`**

```python
import enum
import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    JSON,
    UUID,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class SourceType(str, enum.Enum):
    url = "url"
    pdf = "pdf"


class JobStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    complete = "complete"
    failed = "failed"


class Verdict(str, enum.Enum):
    compliant = "compliant"
    non_compliant = "non_compliant"
    warning = "warning"


class Severity(str, enum.Enum):
    required = "required"
    recommended = "recommended"


class GuidelineSource(Base):
    __tablename__ = "guideline_sources"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[SourceType] = mapped_column(Enum(SourceType), nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_version_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    versions: Mapped[list["GuidelineVersion"]] = relationship(back_populates="source")


class GuidelineVersion(Base):
    __tablename__ = "guideline_versions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    guideline_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("guideline_sources.id"), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshot_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    rule_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    source: Mapped["GuidelineSource"] = relationship(back_populates="versions")
    rules: Mapped[list["Rule"]] = relationship(back_populates="version")


class Rule(Base):
    __tablename__ = "rules"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("guideline_versions.id"), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    rule_text: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[Severity] = mapped_column(Enum(Severity), nullable=False)
    source_excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Any] = mapped_column(Vector(384), nullable=True)

    version: Mapped["GuidelineVersion"] = relationship(back_populates="rules")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus), nullable=False, default=JobStatus.pending, index=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class AuditReport(Base):
    __tablename__ = "audit_reports"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, unique=True)
    overall_score: Mapped[int] = mapped_column(Integer, nullable=False)
    verdict: Mapped[Verdict] = mapped_column(Enum(Verdict), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    findings: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    guideline_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    version_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_models/test_db.py -v
```

Expected: PASS (4 tests)

**Step 5: Commit**

```bash
git add src/compliance/models/db.py tests/unit/test_models/test_db.py
git commit -m "feat: add SQLAlchemy ORM models"
```

---

## Task 4: Pydantic Schemas

**Files:**
- Create: `src/compliance/models/schemas.py`
- Create: `tests/unit/test_models/test_schemas.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_models/test_schemas.py
import uuid
import pytest
from pydantic import ValidationError
from compliance.models.schemas import (
    GuidelineSourceCreate,
    EvaluateRequest,
    AssetType,
    JobResponse,
    AuditReportResponse,
    FindingResponse,
    FindingStatus,
)


def test_guideline_source_requires_name() -> None:
    with pytest.raises(ValidationError):
        GuidelineSourceCreate(source_type="url")  # type: ignore[call-arg]


def test_guideline_source_url_requires_source_url() -> None:
    with pytest.raises(ValidationError):
        GuidelineSourceCreate(name="Test", source_type="url")  # no source_url


def test_evaluate_request_requires_guideline_ids() -> None:
    with pytest.raises(ValidationError):
        EvaluateRequest(asset_type=AssetType.text, asset_content="hello", guideline_ids=[])


def test_job_response_has_status() -> None:
    job = JobResponse(id=uuid.uuid4(), status="pending")
    assert job.status == "pending"


def test_finding_response_structure() -> None:
    f = FindingResponse(
        rule_id=uuid.uuid4(),
        rule_text="Button must be 44pt",
        status=FindingStatus.fail,
        explanation="Button is 32pt",
        suggestion="Increase to 44pt",
        severity="required",
        guideline_reference="Apple Pay, Section 3",
    )
    assert f.status == FindingStatus.fail
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_models/test_schemas.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/models/schemas.py`**

```python
import enum
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator


class SourceType(str, enum.Enum):
    url = "url"
    pdf = "pdf"


class AssetType(str, enum.Enum):
    text = "text"
    image = "image"
    html = "html"
    url = "url"


class JobStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    complete = "complete"
    failed = "failed"


class Verdict(str, enum.Enum):
    compliant = "compliant"
    non_compliant = "non_compliant"
    warning = "warning"


class FindingStatus(str, enum.Enum):
    pass_ = "pass"
    fail = "fail"
    warning = "warning"


# --- Requests ---

class GuidelineSourceCreate(BaseModel):
    name: str = Field(min_length=1)
    source_type: SourceType
    source_url: str | None = None

    @model_validator(mode="after")
    def url_required_for_url_type(self) -> "GuidelineSourceCreate":
        if self.source_type == SourceType.url and not self.source_url:
            raise ValueError("source_url is required when source_type is 'url'")
        return self


class EvaluateRequest(BaseModel):
    asset_type: AssetType
    asset_content: str = Field(min_length=1)
    guideline_ids: list[uuid.UUID] = Field(min_length=1)
    context: str | None = None


# --- Responses ---

class JobResponse(BaseModel):
    id: uuid.UUID
    status: str
    error: str | None = None


class GuidelineVersionResponse(BaseModel):
    id: uuid.UUID
    version_number: int
    rule_count: int
    snapshot_hash: str
    created_at: datetime

    model_config = {"from_attributes": True}


class GuidelineSourceResponse(BaseModel):
    id: uuid.UUID
    name: str
    source_type: SourceType
    source_url: str | None
    current_version_id: uuid.UUID | None
    created_at: datetime
    versions: list[GuidelineVersionResponse] = []

    model_config = {"from_attributes": True}


class FindingResponse(BaseModel):
    rule_id: uuid.UUID
    rule_text: str
    status: FindingStatus
    explanation: str
    suggestion: str
    severity: str
    guideline_reference: str


class AuditReportResponse(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    overall_score: int
    verdict: Verdict
    summary: str
    findings: list[FindingResponse]
    created_at: datetime

    model_config = {"from_attributes": True}


class ApiResponse(BaseModel):
    data: Any
    meta: dict[str, Any] = {}
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_models/test_schemas.py -v
```

Expected: PASS (5 tests)

**Step 5: Commit**

```bash
git add src/compliance/models/schemas.py tests/unit/test_models/test_schemas.py
git commit -m "feat: add Pydantic v2 request/response schemas"
```

---

## Task 5: Database Setup + Alembic Migrations

**Files:**
- Create: `src/compliance/storage/database.py`
- Create: `alembic.ini`
- Create: `alembic/env.py` (via `alembic init`)
- Create: `alembic/versions/001_initial_schema.py`

**Prerequisite:** `docker-compose up -d` must be running.

**Step 1: Write the failing test**

```python
# tests/unit/test_storage/test_database.py
import pytest
from compliance.storage.database import get_engine, get_session_factory


def test_engine_is_async() -> None:
    from sqlalchemy.ext.asyncio import AsyncEngine
    engine = get_engine("postgresql+asyncpg://u:p@localhost/db")
    assert isinstance(engine, AsyncEngine)


def test_session_factory_returns_callable() -> None:
    engine = get_engine("postgresql+asyncpg://u:p@localhost/db")
    factory = get_session_factory(engine)
    assert callable(factory)
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_storage/test_database.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/storage/database.py`**

```python
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from compliance.models.db import Base


def get_engine(database_url: str) -> AsyncEngine:
    return create_async_engine(database_url, echo=False, pool_pre_ping=True)


def get_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def create_tables(engine: AsyncEngine) -> None:
    """Create all tables. Used in tests; prod uses Alembic migrations."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def drop_tables(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_storage/test_database.py -v
```

Expected: PASS

**Step 5: Initialise Alembic**

```bash
uv run alembic init alembic
```

**Step 6: Update `alembic/env.py`** — replace `target_metadata = None` with:

```python
import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from compliance.models.db import Base
from compliance.config import settings

config = context.config
config.set_main_option("sqlalchemy.url", settings.database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

**Step 7: Generate initial migration**

```bash
uv run alembic revision --autogenerate -m "initial schema"
```

**Step 8: Run migration against running PostgreSQL**

```bash
uv run alembic upgrade head
```

Expected: Migration completes without error.

**Step 9: Commit**

```bash
git add src/compliance/storage/database.py alembic/ alembic.ini tests/unit/test_storage/
git commit -m "feat: database setup, SQLAlchemy async engine, Alembic migrations"
```

---

## Task 6: Vector Storage Helpers

**Files:**
- Create: `src/compliance/storage/vectors.py`
- Create: `tests/unit/test_storage/test_vectors.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_storage/test_vectors.py
import numpy as np
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from compliance.storage.vectors import embed_text, cosine_similarity


def test_cosine_similarity_identical_vectors() -> None:
    a = [1.0, 0.0, 0.0]
    b = [1.0, 0.0, 0.0]
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-6


def test_cosine_similarity_orthogonal_vectors() -> None:
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert abs(cosine_similarity(a, b)) < 1e-6


@patch("compliance.storage.vectors._get_model")
def test_embed_text_returns_list(mock_get_model: MagicMock) -> None:
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 384])
    mock_get_model.return_value = mock_model

    result = embed_text("test text")
    assert isinstance(result, list)
    assert len(result) == 384
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_storage/test_vectors.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/storage/vectors.py`**

```python
from functools import lru_cache
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.config import settings


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def embed_text(content: str) -> list[float]:
    """Return a 384-dim embedding for a text string."""
    model = _get_model()
    vectors: np.ndarray = model.encode([content])
    return vectors[0].tolist()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a)
    vb = np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


async def find_similar_rules(
    session: AsyncSession,
    query_embedding: list[float],
    version_ids: list[str],
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Retrieve rules most similar to query_embedding using pgvector cosine distance."""
    if not version_ids:
        return []
    result = await session.execute(
        text("""
            SELECT id, version_id, category, rule_text, severity, source_excerpt,
                   1 - (embedding <=> CAST(:embedding AS vector)) AS similarity
            FROM rules
            WHERE version_id = ANY(:version_ids)
              AND embedding IS NOT NULL
            ORDER BY embedding <=> CAST(:embedding AS vector)
            LIMIT :limit
        """),
        {
            "embedding": str(query_embedding),
            "version_ids": version_ids,
            "limit": limit,
        },
    )
    return [dict(row._mapping) for row in result]
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_storage/test_vectors.py -v
```

Expected: PASS (3 tests). Note: first run downloads the embedding model (~90 MB).

**Step 5: Commit**

```bash
git add src/compliance/storage/vectors.py tests/unit/test_storage/test_vectors.py
git commit -m "feat: embedding helpers and pgvector similarity search"
```

---

## Task 7: Layer ABCs

**Files:**
- Create: `src/compliance/layers/base.py`
- Create: `tests/unit/test_layers/test_base.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_layers/test_base.py
import pytest
from compliance.layers.base import (
    IngestionLayer,
    ExtractionLayer,
    EvaluationLayer,
    Chunk,
    ExtractedRule,
    Asset,
)


def test_chunk_has_content_and_source() -> None:
    c = Chunk(content="text", source_ref="page 1")
    assert c.content == "text"


def test_extracted_rule_has_severity() -> None:
    r = ExtractedRule(
        category="button",
        rule_text="Must be 44pt",
        severity="required",
        source_excerpt="excerpt",
    )
    assert r.severity == "required"


def test_ingestion_layer_is_abstract() -> None:
    with pytest.raises(TypeError):
        IngestionLayer()  # type: ignore[abstract]


def test_extraction_layer_is_abstract() -> None:
    with pytest.raises(TypeError):
        ExtractionLayer()  # type: ignore[abstract]


def test_evaluation_layer_is_abstract() -> None:
    with pytest.raises(TypeError):
        EvaluationLayer()  # type: ignore[abstract]
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_layers/test_base.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/layers/base.py`**

```python
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A piece of text extracted from a guideline source."""
    content: str
    source_ref: str  # e.g. "page 3" or "section 2.1"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedRule:
    """A structured compliance rule produced by the extraction layer."""
    category: str
    rule_text: str
    severity: str  # "required" | "recommended"
    source_excerpt: str


@dataclass
class Asset:
    """A marketing asset submitted for evaluation."""
    type: str  # "text" | "image" | "html" | "url"
    content: str  # text, base64, or URL
    context: str | None = None


@dataclass
class RuleForEvaluation:
    """A rule retrieved from storage, ready for evaluation."""
    id: uuid.UUID
    category: str
    rule_text: str
    severity: str
    source_excerpt: str
    guideline_reference: str


@dataclass
class Finding:
    rule_id: uuid.UUID
    rule_text: str
    status: str  # "pass" | "fail" | "warning"
    explanation: str
    suggestion: str
    severity: str
    guideline_reference: str


@dataclass
class EvaluationResult:
    overall_score: int  # 0-100
    verdict: str  # "compliant" | "non_compliant" | "warning"
    summary: str
    findings: list[Finding]


class IngestionLayer(ABC):
    """Fetch source content and return chunks. Always needed."""

    @abstractmethod
    async def ingest(self, source_url: str | None, source_data: bytes | None) -> list[Chunk]:
        """Return chunked text from a URL or raw bytes (PDF)."""
        ...


class ExtractionLayer(ABC):
    """Extract structured rules from chunks.

    Removable: when capable LLMs can evaluate directly from raw text,
    replace with a no-op that returns an empty list and use the chunks
    directly in the evaluation layer.
    """

    @abstractmethod
    async def extract_rules(self, chunks: list[Chunk], guideline_name: str) -> list[ExtractedRule]:
        ...


class EvaluationLayer(ABC):
    """Evaluate an asset against rules.

    Replaceable: swap RAGEvaluationLayer for a DirectEvaluationLayer
    that passes raw guideline text to the LLM without structured rule lookup.
    """

    @abstractmethod
    async def evaluate(self, asset: Asset, rules: list[RuleForEvaluation]) -> EvaluationResult:
        ...
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_layers/test_base.py -v
```

Expected: PASS (5 tests)

**Step 5: Commit**

```bash
git add src/compliance/layers/base.py tests/unit/test_layers/test_base.py
git commit -m "feat: define swappable layer ABCs and data types"
```

---

## Task 8: Web Ingestion Layer

**Files:**
- Create: `src/compliance/layers/ingestion/web.py`
- Create: `tests/unit/test_layers/test_web_ingestion.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_layers/test_web_ingestion.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from compliance.layers.ingestion.web import WebIngestionLayer


@pytest.fixture
def layer() -> WebIngestionLayer:
    return WebIngestionLayer(chunk_size=500, chunk_overlap=50)


@pytest.mark.anyio
async def test_ingest_url_returns_chunks(layer: WebIngestionLayer) -> None:
    html = "<html><body><p>The Apple Pay button must be 44pt minimum height.</p><p>Use only approved colors.</p></body></html>"
    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client_cls.return_value = mock_client

        chunks = await layer.ingest(source_url="https://example.com/guidelines", source_data=None)

    assert len(chunks) > 0
    assert any("44pt" in c.content for c in chunks)


@pytest.mark.anyio
async def test_ingest_raises_on_http_error(layer: WebIngestionLayer) -> None:
    import httpx
    with patch("httpx.AsyncClient") as mock_client_cls:
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client.get = AsyncMock(side_effect=httpx.HTTPStatusError("404", request=MagicMock(), response=MagicMock()))
        mock_client_cls.return_value = mock_client

        with pytest.raises(httpx.HTTPStatusError):
            await layer.ingest(source_url="https://example.com/404", source_data=None)


def test_chunk_text_splits_on_size(layer: WebIngestionLayer) -> None:
    text = "word " * 200  # 1000 chars
    chunks = layer._chunk_text(text, source_ref="test")
    assert len(chunks) > 1
    assert all(len(c.content) <= layer.chunk_size + layer.chunk_overlap for c in chunks)
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_layers/test_web_ingestion.py -v
```

Expected: `ImportError`

**Step 3: Implement `src/compliance/layers/ingestion/web.py`**

```python
import httpx
from bs4 import BeautifulSoup

from compliance.layers.base import Chunk, IngestionLayer


class WebIngestionLayer(IngestionLayer):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def ingest(self, source_url: str | None, source_data: bytes | None) -> list[Chunk]:
        if source_url is None:
            raise ValueError("WebIngestionLayer requires source_url")
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            response = await client.get(source_url)
            response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        return self._chunk_text(text, source_ref=source_url)

    def _chunk_text(self, text: str, source_ref: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            if chunk_text.strip():
                chunks.append(Chunk(content=chunk_text.strip(), source_ref=source_ref))
            start += self.chunk_size - self.chunk_overlap
        return chunks
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_layers/test_web_ingestion.py -v
```

Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add src/compliance/layers/ingestion/web.py tests/unit/test_layers/test_web_ingestion.py
git commit -m "feat: WebIngestionLayer - fetch and chunk web pages"
```

---

## Task 9: PDF Ingestion Layer

**Files:**
- Create: `src/compliance/layers/ingestion/pdf.py`
- Create: `tests/unit/test_layers/test_pdf_ingestion.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_layers/test_pdf_ingestion.py
import io
import pytest
from unittest.mock import MagicMock, patch
from compliance.layers.ingestion.pdf import PDFIngestionLayer


@pytest.fixture
def layer() -> PDFIngestionLayer:
    return PDFIngestionLayer(chunk_size=500, chunk_overlap=50)


@pytest.mark.anyio
async def test_ingest_pdf_bytes_returns_chunks(layer: PDFIngestionLayer) -> None:
    mock_doc = MagicMock()
    mock_page = MagicMock()
    mock_page.get_text.return_value = "The button must be 44pt minimum. Use approved colors only. " * 20
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_page, mock_page]))
    mock_doc.__len__ = MagicMock(return_value=2)

    with patch("fitz.open", return_value=mock_doc):
        chunks = await layer.ingest(source_url=None, source_data=b"%PDF-fake")

    assert len(chunks) > 0


@pytest.mark.anyio
async def test_ingest_raises_without_data(layer: PDFIngestionLayer) -> None:
    with pytest.raises(ValueError, match="PDFIngestionLayer requires source_data"):
        await layer.ingest(source_url=None, source_data=None)
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_layers/test_pdf_ingestion.py -v
```

**Step 3: Implement `src/compliance/layers/ingestion/pdf.py`**

```python
import fitz  # pymupdf

from compliance.layers.base import Chunk, IngestionLayer


class PDFIngestionLayer(IngestionLayer):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def ingest(self, source_url: str | None, source_data: bytes | None) -> list[Chunk]:
        if source_data is None:
            raise ValueError("PDFIngestionLayer requires source_data")
        doc = fitz.open(stream=source_data, filetype="pdf")
        full_text_parts: list[tuple[str, int]] = []
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()  # type: ignore[attr-defined]
            if text.strip():
                full_text_parts.append((text, page_num))
        return self._chunk_pages(full_text_parts)

    def _chunk_pages(self, pages: list[tuple[str, int]]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for text, page_num in pages:
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                content = text[start:end].strip()
                if content:
                    chunks.append(Chunk(content=content, source_ref=f"page {page_num}"))
                start += self.chunk_size - self.chunk_overlap
        return chunks
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_layers/test_pdf_ingestion.py -v
```

Expected: PASS

**Step 5: Commit**

```bash
git add src/compliance/layers/ingestion/pdf.py tests/unit/test_layers/test_pdf_ingestion.py
git commit -m "feat: PDFIngestionLayer - parse and chunk PDF documents"
```

---

## Task 10: LLM Extraction Layer

**Files:**
- Create: `src/compliance/layers/extraction/llm.py`
- Create: `tests/unit/test_layers/test_llm_extraction.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_layers/test_llm_extraction.py
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from compliance.layers.base import Chunk
from compliance.layers.extraction.llm import LLMExtractionLayer

MOCK_RULES_JSON = json.dumps([
    {
        "category": "button_usage",
        "rule_text": "The Apple Pay button must be at least 44pt in height",
        "severity": "required",
        "source_excerpt": "button must be at least 44pt"
    }
])


@pytest.fixture
def layer() -> LLMExtractionLayer:
    return LLMExtractionLayer(api_key="sk-test", model="claude-sonnet-4-6")


@pytest.mark.anyio
async def test_extract_rules_returns_extracted_rules(layer: LLMExtractionLayer) -> None:
    chunks = [Chunk(content="button must be at least 44pt in height", source_ref="page 1")]

    mock_message = MagicMock()
    mock_content = MagicMock()
    mock_content.text = MOCK_RULES_JSON
    mock_message.content = [mock_content]

    with patch.object(layer._client.messages, "create", new=AsyncMock(return_value=mock_message)):
        rules = await layer.extract_rules(chunks, guideline_name="Apple Pay")

    assert len(rules) == 1
    assert rules[0].category == "button_usage"
    assert rules[0].severity == "required"


@pytest.mark.anyio
async def test_extract_rules_handles_empty_chunks(layer: LLMExtractionLayer) -> None:
    rules = await layer.extract_rules([], guideline_name="Apple Pay")
    assert rules == []


@pytest.mark.anyio
async def test_extract_rules_skips_invalid_json_chunk(layer: LLMExtractionLayer) -> None:
    chunks = [Chunk(content="valid guideline text", source_ref="page 1")]

    mock_message = MagicMock()
    mock_content = MagicMock()
    mock_content.text = "not valid json"
    mock_message.content = [mock_content]

    with patch.object(layer._client.messages, "create", new=AsyncMock(return_value=mock_message)):
        rules = await layer.extract_rules(chunks, guideline_name="Apple Pay")

    assert rules == []
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_layers/test_llm_extraction.py -v
```

**Step 3: Implement `src/compliance/layers/extraction/llm.py`**

```python
import json
import logging

import anthropic

from compliance.layers.base import Chunk, ExtractedRule, ExtractionLayer

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You are a compliance rule extractor. Given text from a brand/marketing guideline document, extract every specific, testable compliance rule.

Return ONLY a JSON array. Each element must have:
- category: string (e.g. "button_usage", "copy", "color", "spacing", "logo", "general")
- rule_text: string (the complete, precise rule)
- severity: "required" | "recommended"
- source_excerpt: string (the verbatim text this rule was derived from, max 200 chars)

If no rules are found, return [].
Do not include any text outside the JSON array."""


class LLMExtractionLayer(ExtractionLayer):
    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model

    async def extract_rules(self, chunks: list[Chunk], guideline_name: str) -> list[ExtractedRule]:
        if not chunks:
            return []
        all_rules: list[ExtractedRule] = []
        for chunk in chunks:
            rules = await self._extract_from_chunk(chunk, guideline_name)
            all_rules.extend(rules)
        return all_rules

    async def _extract_from_chunk(self, chunk: Chunk, guideline_name: str) -> list[ExtractedRule]:
        try:
            message = await self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=EXTRACTION_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": f"Guideline: {guideline_name}\nSource: {chunk.source_ref}\n\n{chunk.content}",
                    }
                ],
            )
            raw = message.content[0].text
            data = json.loads(raw)
            return [
                ExtractedRule(
                    category=item["category"],
                    rule_text=item["rule_text"],
                    severity=item["severity"],
                    source_excerpt=item["source_excerpt"],
                )
                for item in data
                if isinstance(item, dict)
            ]
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.warning("Failed to extract rules from chunk %s: %s", chunk.source_ref, e)
            return []
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_layers/test_llm_extraction.py -v
```

Expected: PASS (3 tests)

**Step 5: Commit**

```bash
git add src/compliance/layers/extraction/llm.py tests/unit/test_layers/test_llm_extraction.py
git commit -m "feat: LLMExtractionLayer - extract structured rules via Claude API"
```

---

## Task 11: RAG Evaluation Layer

**Files:**
- Create: `src/compliance/layers/evaluation/rag.py`
- Create: `tests/unit/test_layers/test_rag_evaluation.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_layers/test_rag_evaluation.py
import json
import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from compliance.layers.base import Asset, RuleForEvaluation
from compliance.layers.evaluation.rag import RAGEvaluationLayer

MOCK_FINDINGS_JSON = json.dumps({
    "overall_score": 72,
    "verdict": "non_compliant",
    "summary": "2 required violations found",
    "findings": [
        {
            "rule_id": str(uuid.uuid4()),
            "rule_text": "Button must be 44pt",
            "status": "fail",
            "explanation": "Button is 32pt",
            "suggestion": "Increase to 44pt",
            "severity": "required",
            "guideline_reference": "Apple Pay, Section 3"
        }
    ]
})


@pytest.fixture
def layer() -> RAGEvaluationLayer:
    return RAGEvaluationLayer(api_key="sk-test", model="claude-sonnet-4-6")


@pytest.fixture
def rules() -> list[RuleForEvaluation]:
    return [
        RuleForEvaluation(
            id=uuid.uuid4(),
            category="button_usage",
            rule_text="Button must be at least 44pt",
            severity="required",
            source_excerpt="excerpt",
            guideline_reference="Apple Pay, Section 3",
        )
    ]


@pytest.mark.anyio
async def test_evaluate_returns_result(layer: RAGEvaluationLayer, rules: list[RuleForEvaluation]) -> None:
    asset = Asset(type="text", content="Our checkout uses a 32pt pay button.")

    mock_message = MagicMock()
    mock_content = MagicMock()
    mock_content.text = MOCK_FINDINGS_JSON
    mock_message.content = [mock_content]

    with patch.object(layer._client.messages, "create", new=AsyncMock(return_value=mock_message)):
        result = await layer.evaluate(asset, rules)

    assert result.overall_score == 72
    assert result.verdict == "non_compliant"
    assert len(result.findings) == 1


@pytest.mark.anyio
async def test_evaluate_with_no_rules_returns_perfect_score(layer: RAGEvaluationLayer) -> None:
    asset = Asset(type="text", content="Some marketing text.")
    result = await layer.evaluate(asset, [])
    assert result.overall_score == 100
    assert result.verdict == "compliant"
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_layers/test_rag_evaluation.py -v
```

**Step 3: Implement `src/compliance/layers/evaluation/rag.py`**

```python
import json
import logging
import uuid

import anthropic

from compliance.layers.base import (
    Asset,
    EvaluationLayer,
    EvaluationResult,
    Finding,
    RuleForEvaluation,
)

logger = logging.getLogger(__name__)

EVALUATION_SYSTEM_PROMPT = """You are a marketing compliance auditor. Evaluate the provided marketing asset against the given compliance rules.

Return ONLY a JSON object with this structure:
{
  "overall_score": <integer 0-100>,
  "verdict": "compliant" | "non_compliant" | "warning",
  "summary": "<one sentence summary>",
  "findings": [
    {
      "rule_id": "<uuid from the rule>",
      "rule_text": "<the rule text>",
      "status": "pass" | "fail" | "warning",
      "explanation": "<why this passed or failed>",
      "suggestion": "<specific fix if failed, empty string if passed>",
      "severity": "required" | "recommended",
      "guideline_reference": "<source reference>"
    }
  ]
}

Score: 100 = fully compliant. Deduct points based on severity and count of violations.
Verdict: "compliant" if score >= 90, "warning" if 70-89, "non_compliant" if < 70."""


class RAGEvaluationLayer(EvaluationLayer):
    def __init__(self, api_key: str, model: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self._model = model

    async def evaluate(self, asset: Asset, rules: list[RuleForEvaluation]) -> EvaluationResult:
        if not rules:
            return EvaluationResult(
                overall_score=100,
                verdict="compliant",
                summary="No compliance rules to evaluate against.",
                findings=[],
            )
        rules_text = "\n".join(
            f"- [{r.id}] [{r.severity.upper()}] {r.rule_text} (ref: {r.guideline_reference})"
            for r in rules
        )
        context_note = f"\nContext: {asset.context}" if asset.context else ""
        user_message = (
            f"Asset type: {asset.type}{context_note}\n\n"
            f"Asset content:\n{asset.content}\n\n"
            f"Compliance rules to check:\n{rules_text}"
        )
        message = await self._client.messages.create(
            model=self._model,
            max_tokens=4096,
            system=EVALUATION_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        raw = message.content[0].text
        data = json.loads(raw)
        findings = [
            Finding(
                rule_id=uuid.UUID(f["rule_id"]) if f.get("rule_id") else uuid.uuid4(),
                rule_text=f["rule_text"],
                status=f["status"],
                explanation=f["explanation"],
                suggestion=f.get("suggestion", ""),
                severity=f["severity"],
                guideline_reference=f["guideline_reference"],
            )
            for f in data.get("findings", [])
        ]
        return EvaluationResult(
            overall_score=data["overall_score"],
            verdict=data["verdict"],
            summary=data["summary"],
            findings=findings,
        )
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_layers/test_rag_evaluation.py -v
```

Expected: PASS (2 tests)

**Step 5: Commit**

```bash
git add src/compliance/layers/evaluation/rag.py tests/unit/test_layers/test_rag_evaluation.py
git commit -m "feat: RAGEvaluationLayer - evaluate assets via Claude API with rule context"
```

---

## Task 12: Job Queue Infrastructure

**Files:**
- Create: `src/compliance/workers/queue.py`
- Create: `tests/unit/test_workers/test_queue.py`
- Create: `tests/unit/test_workers/__init__.py`

**Step 1: Write the failing test**

```python
# tests/unit/test_workers/test_queue.py
import uuid
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from compliance.workers.queue import enqueue_job, JobType


def test_job_type_values() -> None:
    assert JobType.INGEST in JobType
    assert JobType.EXTRACT in JobType
    assert JobType.EVALUATE in JobType


@pytest.mark.anyio
async def test_enqueue_job_returns_uuid() -> None:
    mock_session = AsyncMock()
    mock_session.add = MagicMock()
    mock_session.commit = AsyncMock()

    # Capture the Job object added to session
    added_job = None
    def capture_add(obj: object) -> None:
        nonlocal added_job
        added_job = obj
    mock_session.add.side_effect = capture_add

    job_id = await enqueue_job(mock_session, JobType.INGEST, {"source_id": "abc"})
    assert isinstance(job_id, uuid.UUID)
    mock_session.commit.assert_called_once()
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/unit/test_workers/test_queue.py -v
```

**Step 3: Implement `src/compliance/workers/queue.py`**

```python
import asyncio
import enum
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance.models.db import Job, JobStatus

logger = logging.getLogger(__name__)


class JobType(str, enum.Enum):
    INGEST = "ingest"
    EXTRACT = "extract"
    EVALUATE = "evaluate"


async def enqueue_job(
    session: AsyncSession, job_type: JobType, payload: dict[str, Any]
) -> uuid.UUID:
    job = Job(type=job_type.value, payload=payload, status=JobStatus.pending)
    session.add(job)
    await session.commit()
    return job.id


async def poll_and_process(
    session_factory: async_sessionmaker[AsyncSession],
    job_type: JobType,
    handler: Callable[[dict[str, Any]], Awaitable[None]],
    max_retries: int = 3,
    poll_interval: float = 1.0,
) -> None:
    """Poll for pending jobs and process them. Runs until cancelled."""
    while True:
        async with session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    select(Job)
                    .where(Job.type == job_type.value, Job.status == JobStatus.pending)
                    .with_for_update(skip_locked=True)
                    .order_by(Job.created_at)
                    .limit(1)
                )
                job = result.scalar_one_or_none()
                if job is None:
                    await asyncio.sleep(poll_interval)
                    continue
                job.status = JobStatus.running
                job.attempts = (job.attempts or 0) + 1
            try:
                await handler(job.payload)
                async with session_factory() as s2:
                    async with s2.begin():
                        j = await s2.get(Job, job.id)
                        if j:
                            j.status = JobStatus.complete
            except Exception as exc:
                logger.exception("Job %s failed (attempt %d): %s", job.id, job.attempts, exc)
                async with session_factory() as s2:
                    async with s2.begin():
                        j = await s2.get(Job, job.id)
                        if j:
                            j.status = JobStatus.pending if job.attempts < max_retries else JobStatus.failed
                            j.error = str(exc)
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/unit/test_workers/test_queue.py -v
```

Expected: PASS

**Step 5: Commit**

```bash
git add src/compliance/workers/queue.py tests/unit/test_workers/
git commit -m "feat: PostgreSQL-backed job queue with SELECT FOR UPDATE SKIP LOCKED"
```

---

## Task 13: Worker Handlers

**Files:**
- Create: `src/compliance/workers/ingestion.py`
- Create: `src/compliance/workers/extraction.py`
- Create: `src/compliance/workers/evaluation.py`
- Create: `src/compliance/workers/main.py`

**Step 1: Create `src/compliance/workers/ingestion.py`**

```python
import hashlib
import logging
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, AsyncSession

from compliance.config import settings
from compliance.layers.ingestion.pdf import PDFIngestionLayer
from compliance.layers.ingestion.web import WebIngestionLayer
from compliance.models.db import GuidelineSource, GuidelineVersion, JobStatus, SourceType
from compliance.workers.queue import JobType, enqueue_job

logger = logging.getLogger(__name__)


async def handle_ingest(
    payload: dict[str, Any],
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_id = payload["source_id"]
    async with session_factory() as session:
        source = await session.get(GuidelineSource, source_id)
        if source is None:
            raise ValueError(f"GuidelineSource {source_id} not found")

        if source.source_type == SourceType.url:
            layer = WebIngestionLayer()
            chunks = await layer.ingest(source_url=source.source_url, source_data=None)
        else:
            raw_bytes: bytes = payload["pdf_bytes"]
            layer_pdf = PDFIngestionLayer()
            chunks = await layer_pdf.ingest(source_url=None, source_data=raw_bytes)

        content_hash = hashlib.sha256(
            "".join(c.content for c in chunks).encode()
        ).hexdigest()

        # Find next version number
        result = await session.execute(
            select(GuidelineVersion)
            .where(GuidelineVersion.guideline_id == source_id)
            .order_by(GuidelineVersion.version_number.desc())
            .limit(1)
        )
        last_version = result.scalar_one_or_none()
        next_version_num = (last_version.version_number + 1) if last_version else 1

        version = GuidelineVersion(
            guideline_id=source.id,
            version_number=next_version_num,
            snapshot_hash=content_hash,
            rule_count=0,
        )
        session.add(version)
        await session.commit()

        # Enqueue extraction job
        await enqueue_job(
            session,
            JobType.EXTRACT,
            {
                "version_id": str(version.id),
                "source_id": str(source.id),
                "chunks": [{"content": c.content, "source_ref": c.source_ref} for c in chunks],
            },
        )
        logger.info("Ingested %d chunks for source %s, version %d", len(chunks), source_id, next_version_num)
```

**Step 2: Create `src/compliance/workers/extraction.py`**

```python
import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance.config import settings
from compliance.layers.base import Chunk
from compliance.layers.extraction.llm import LLMExtractionLayer
from compliance.models.db import GuidelineSource, GuidelineVersion, Rule
from compliance.storage.vectors import embed_text

logger = logging.getLogger(__name__)


async def handle_extract(
    payload: dict[str, Any],
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    version_id = payload["version_id"]
    source_id = payload["source_id"]
    raw_chunks = payload["chunks"]

    chunks = [Chunk(content=c["content"], source_ref=c["source_ref"]) for c in raw_chunks]

    layer = LLMExtractionLayer(api_key=settings.anthropic_api_key, model=settings.claude_model)

    async with session_factory() as session:
        source = await session.get(GuidelineSource, source_id)
        source_name = source.name if source else "Unknown"

    rules_extracted = await layer.extract_rules(chunks, guideline_name=source_name)

    async with session_factory() as session:
        for extracted in rules_extracted:
            embedding = embed_text(extracted.rule_text)
            rule = Rule(
                version_id=version_id,
                category=extracted.category,
                rule_text=extracted.rule_text,
                severity=extracted.severity,  # type: ignore[arg-type]
                source_excerpt=extracted.source_excerpt,
                embedding=embedding,
            )
            session.add(rule)

        version = await session.get(GuidelineVersion, version_id)
        if version:
            version.rule_count = len(rules_extracted)
            # Update parent source's current_version_id
            source = await session.get(GuidelineSource, source_id)
            if source:
                source.current_version_id = version.id

        await session.commit()
        logger.info("Extracted %d rules for version %s", len(rules_extracted), version_id)
```

**Step 3: Create `src/compliance/workers/evaluation.py`**

```python
import logging
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance.config import settings
from compliance.layers.base import Asset, RuleForEvaluation
from compliance.layers.evaluation.rag import RAGEvaluationLayer
from compliance.models.db import AuditReport
from compliance.storage.vectors import embed_text, find_similar_rules

logger = logging.getLogger(__name__)


async def handle_evaluate(
    payload: dict[str, Any],
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    job_id = payload["job_id"]
    asset_type = payload["asset_type"]
    asset_content = payload["asset_content"]
    version_ids: list[str] = payload["version_ids"]
    guideline_ids: list[str] = payload["guideline_ids"]
    context = payload.get("context")

    asset = Asset(type=asset_type, content=asset_content, context=context)
    query_embedding = embed_text(asset_content)

    async with session_factory() as session:
        raw_rules = await find_similar_rules(session, query_embedding, version_ids, limit=30)

    rules = [
        RuleForEvaluation(
            id=r["id"],
            category=r["category"],
            rule_text=r["rule_text"],
            severity=str(r["severity"].value if hasattr(r["severity"], "value") else r["severity"]),
            source_excerpt=r["source_excerpt"],
            guideline_reference=f"Version {r['version_id']}",
        )
        for r in raw_rules
    ]

    layer = RAGEvaluationLayer(api_key=settings.anthropic_api_key, model=settings.claude_model)
    result = await layer.evaluate(asset, rules)

    async with session_factory() as session:
        report = AuditReport(
            job_id=uuid.UUID(job_id),
            overall_score=result.overall_score,
            verdict=result.verdict,  # type: ignore[arg-type]
            summary=result.summary,
            findings=[
                {
                    "rule_id": str(f.rule_id),
                    "rule_text": f.rule_text,
                    "status": f.status,
                    "explanation": f.explanation,
                    "suggestion": f.suggestion,
                    "severity": f.severity,
                    "guideline_reference": f.guideline_reference,
                }
                for f in result.findings
            ],
            guideline_ids=guideline_ids,
            version_ids=version_ids,
        )
        session.add(report)
        await session.commit()
        logger.info("Evaluation complete for job %s: score=%d verdict=%s", job_id, result.overall_score, result.verdict)
```

**Step 4: Create `src/compliance/workers/main.py`**

```python
"""Worker entry point — runs all three job type pollers concurrently."""
import asyncio
import logging

from compliance.config import settings
from compliance.storage.database import get_engine, get_session_factory
from compliance.workers.evaluation import handle_evaluate
from compliance.workers.extraction import handle_extract
from compliance.workers.ingestion import handle_ingest
from compliance.workers.queue import JobType, poll_and_process

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


async def main() -> None:
    engine = get_engine(settings.database_url)
    session_factory = get_session_factory(engine)

    async def ingest_handler(payload: dict) -> None:
        await handle_ingest(payload, session_factory)

    async def extract_handler(payload: dict) -> None:
        await handle_extract(payload, session_factory)

    async def evaluate_handler(payload: dict) -> None:
        await handle_evaluate(payload, session_factory)

    logger.info("Starting workers...")
    await asyncio.gather(
        poll_and_process(session_factory, JobType.INGEST, ingest_handler, poll_interval=settings.worker_poll_interval),
        poll_and_process(session_factory, JobType.EXTRACT, extract_handler, poll_interval=settings.worker_poll_interval),
        poll_and_process(session_factory, JobType.EVALUATE, evaluate_handler, poll_interval=settings.worker_poll_interval),
    )


def run() -> None:
    asyncio.run(main())


if __name__ == "__main__":
    run()
```

**Step 5: Run all unit tests**

```bash
uv run pytest tests/unit/ -v
```

Expected: All pass.

**Step 6: Commit**

```bash
git add src/compliance/workers/
git commit -m "feat: worker handlers for ingestion, extraction, and evaluation jobs"
```

---

## Task 14: Guidelines API

**Files:**
- Create: `src/compliance/api/guidelines.py`
- Create: `tests/integration/conftest.py`
- Create: `tests/integration/test_guidelines_api.py`

**Step 1: Create integration test fixtures**

```python
# tests/integration/conftest.py
import pytest
import pytest_anyio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.api import create_app
from compliance.storage.database import create_tables, drop_tables, get_engine, get_session_factory
from compliance.config import Settings


TEST_DATABASE_URL = "postgresql+asyncpg://compliance:compliance@localhost:5432/compliance_test"


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
async def engine():
    e = get_engine(TEST_DATABASE_URL)
    await create_tables(e)
    yield e
    await drop_tables(e)
    await e.dispose()


@pytest.fixture
async def session(engine):
    factory = get_session_factory(engine)
    async with factory() as s:
        yield s


@pytest.fixture
async def client(engine):
    test_settings = Settings(
        database_url=TEST_DATABASE_URL,
        anthropic_api_key="sk-test-key",
    )
    app = create_app(test_settings, get_session_factory(engine))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
```

**Step 2: Write failing integration test**

```python
# tests/integration/test_guidelines_api.py
import pytest


@pytest.mark.anyio
async def test_create_guideline_source_url(client) -> None:
    response = await client.post("/guidelines", json={
        "name": "Apple Pay Marketing",
        "source_type": "url",
        "source_url": "https://developer.apple.com/apple-pay/marketing/",
    })
    assert response.status_code == 202
    data = response.json()
    assert "id" in data["data"]
    assert "job_id" in data["meta"]


@pytest.mark.anyio
async def test_create_guideline_validates_url_type(client) -> None:
    response = await client.post("/guidelines", json={
        "name": "Missing URL",
        "source_type": "url",
    })
    assert response.status_code == 422


@pytest.mark.anyio
async def test_list_guidelines_empty(client) -> None:
    response = await client.get("/guidelines")
    assert response.status_code == 200
    assert isinstance(response.json()["data"], list)


@pytest.mark.anyio
async def test_get_guideline_not_found(client) -> None:
    import uuid
    response = await client.get(f"/guidelines/{uuid.uuid4()}")
    assert response.status_code == 404
```

**Step 3: Run to verify it fails**

```bash
uv run pytest tests/integration/test_guidelines_api.py -v
```

Expected: `ImportError` or connection error.

**Step 4: Implement `src/compliance/api/guidelines.py`**

```python
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.models.db import GuidelineSource, GuidelineVersion, SourceType as DBSourceType
from compliance.models.schemas import (
    ApiResponse,
    GuidelineSourceCreate,
    GuidelineSourceResponse,
    GuidelineVersionResponse,
)
from compliance.workers.queue import JobType, enqueue_job

router = APIRouter(prefix="/guidelines", tags=["guidelines"])


@router.post("", status_code=202)
async def create_guideline(
    body: GuidelineSourceCreate,
    session: AsyncSession = Depends(lambda: None),  # replaced in create_app
) -> ApiResponse:
    source = GuidelineSource(
        name=body.name,
        source_type=DBSourceType(body.source_type.value),
        source_url=body.source_url,
    )
    session.add(source)
    await session.flush()

    job_id = await enqueue_job(
        session,
        JobType.INGEST,
        {"source_id": str(source.id)},
    )
    await session.commit()
    return ApiResponse(
        data={"id": str(source.id), "name": source.name},
        meta={"job_id": str(job_id)},
    )


@router.get("")
async def list_guidelines(
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    result = await session.execute(select(GuidelineSource).order_by(GuidelineSource.created_at.desc()))
    sources = result.scalars().all()
    return ApiResponse(data=[GuidelineSourceResponse.model_validate(s) for s in sources])


@router.get("/{guideline_id}")
async def get_guideline(
    guideline_id: uuid.UUID,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    source = await session.get(GuidelineSource, guideline_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Guideline not found")
    result = await session.execute(
        select(GuidelineVersion)
        .where(GuidelineVersion.guideline_id == guideline_id)
        .order_by(GuidelineVersion.version_number.desc())
    )
    versions = result.scalars().all()
    response = GuidelineSourceResponse.model_validate(source)
    response.versions = [GuidelineVersionResponse.model_validate(v) for v in versions]
    return ApiResponse(data=response)


@router.post("/{guideline_id}/sync", status_code=202)
async def sync_guideline(
    guideline_id: uuid.UUID,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    source = await session.get(GuidelineSource, guideline_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Guideline not found")
    job_id = await enqueue_job(session, JobType.INGEST, {"source_id": str(source.id)})
    await session.commit()
    return ApiResponse(data={"id": str(source.id)}, meta={"job_id": str(job_id)})
```

**Step 5: Create `src/compliance/api/__init__.py`** (the app factory — required before tests pass)

```python
from collections.abc import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance.api.guidelines import router as guidelines_router
from compliance.api.evaluate import router as evaluate_router
from compliance.api.jobs import router as jobs_router
from compliance.api.reports import router as reports_router
from compliance.config import Settings


def create_app(
    cfg: Settings,
    session_factory: async_sessionmaker[AsyncSession],
) -> FastAPI:
    app = FastAPI(title="Brand Asset Compliance Service", version="0.1.0")

    async def get_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    # Wire session dependency into all routers
    for router in [guidelines_router, evaluate_router, jobs_router, reports_router]:
        for route in router.routes:
            for dep in getattr(route, "dependencies", []):
                pass  # dependency override happens via app.dependency_overrides

    app.include_router(guidelines_router)
    app.include_router(evaluate_router)
    app.include_router(jobs_router)
    app.include_router(reports_router)

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={
                "type": "about:blank",
                "title": "Internal Server Error",
                "detail": str(exc),
            },
        )

    return app
```

> **Note:** The session dependency injection uses `app.dependency_overrides`. See Task 16 for the complete wiring pattern.

**Step 6: Run integration tests**

```bash
uv run pytest tests/integration/test_guidelines_api.py -v
```

Expected: PASS (requires running PostgreSQL)

**Step 7: Commit**

```bash
git add src/compliance/api/ tests/integration/
git commit -m "feat: guidelines CRUD API endpoints"
```

---

## Task 15: Evaluate and Jobs API

**Files:**
- Create: `src/compliance/api/evaluate.py`
- Create: `src/compliance/api/jobs.py`
- Create: `tests/integration/test_evaluate_api.py`

**Step 1: Write failing test**

```python
# tests/integration/test_evaluate_api.py
import uuid
import pytest


@pytest.mark.anyio
async def test_evaluate_returns_job_id(client) -> None:
    # Create a guideline first (without requiring it to be ready)
    create_resp = await client.post("/guidelines", json={
        "name": "Test Guidelines",
        "source_type": "url",
        "source_url": "https://example.com/guidelines",
    })
    guideline_id = create_resp.json()["data"]["id"]

    response = await client.post("/evaluate", json={
        "asset_type": "text",
        "asset_content": "Click the Apple Pay button to checkout",
        "guideline_ids": [guideline_id],
    })
    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data["meta"]


@pytest.mark.anyio
async def test_evaluate_validates_empty_guideline_ids(client) -> None:
    response = await client.post("/evaluate", json={
        "asset_type": "text",
        "asset_content": "some content",
        "guideline_ids": [],
    })
    assert response.status_code == 422


@pytest.mark.anyio
async def test_get_job_status(client) -> None:
    create_resp = await client.post("/guidelines", json={
        "name": "Test",
        "source_type": "url",
        "source_url": "https://example.com",
    })
    job_id = create_resp.json()["meta"]["job_id"]
    response = await client.get(f"/jobs/{job_id}")
    assert response.status_code == 200
    assert response.json()["data"]["status"] in {"pending", "running", "complete", "failed"}


@pytest.mark.anyio
async def test_get_job_not_found(client) -> None:
    response = await client.get(f"/jobs/{uuid.uuid4()}")
    assert response.status_code == 404
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/integration/test_evaluate_api.py -v
```

**Step 3: Implement `src/compliance/api/evaluate.py`**

```python
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.models.db import GuidelineSource, GuidelineVersion
from compliance.models.schemas import ApiResponse, EvaluateRequest
from compliance.workers.queue import JobType, enqueue_job

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


@router.post("", status_code=202)
async def submit_evaluation(
    body: EvaluateRequest,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    # Validate all guideline IDs exist
    sources = []
    for gid in body.guideline_ids:
        source = await session.get(GuidelineSource, gid)
        if source is None:
            raise HTTPException(status_code=404, detail=f"Guideline {gid} not found")
        sources.append(source)

    # Pin to current versions (use latest version per guideline)
    version_ids: list[str] = []
    for source in sources:
        if source.current_version_id:
            version_ids.append(str(source.current_version_id))

    job_id = await enqueue_job(
        session,
        JobType.EVALUATE,
        {
            "job_id": str(uuid.uuid4()),  # report ties to this ID
            "asset_type": body.asset_type.value,
            "asset_content": body.asset_content,
            "guideline_ids": [str(g) for g in body.guideline_ids],
            "version_ids": version_ids,
            "context": body.context,
        },
    )
    await session.commit()
    return ApiResponse(data={}, meta={"job_id": str(job_id)})
```

**Step 4: Implement `src/compliance/api/jobs.py`**

```python
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.models.db import Job
from compliance.models.schemas import ApiResponse, JobResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}")
async def get_job_status(
    job_id: uuid.UUID,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    job = await session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return ApiResponse(
        data=JobResponse(id=job.id, status=job.status.value, error=job.error)
    )
```

**Step 5: Run to verify it passes**

```bash
uv run pytest tests/integration/test_evaluate_api.py -v
```

Expected: PASS

**Step 6: Commit**

```bash
git add src/compliance/api/evaluate.py src/compliance/api/jobs.py tests/integration/test_evaluate_api.py
git commit -m "feat: evaluate and job status API endpoints"
```

---

## Task 16: Reports API + App Wiring

**Files:**
- Create: `src/compliance/api/reports.py`
- Update: `src/compliance/api/__init__.py` (complete dependency injection)
- Create: `src/compliance/main.py`
- Create: `tests/integration/test_reports_api.py`

**Step 1: Write failing test**

```python
# tests/integration/test_reports_api.py
import uuid
import pytest


@pytest.mark.anyio
async def test_list_reports_empty(client) -> None:
    response = await client.get("/reports")
    assert response.status_code == 200
    assert isinstance(response.json()["data"], list)


@pytest.mark.anyio
async def test_get_report_not_found(client) -> None:
    response = await client.get(f"/reports/{uuid.uuid4()}")
    assert response.status_code == 404
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/integration/test_reports_api.py -v
```

**Step 3: Implement `src/compliance/api/reports.py`**

```python
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from compliance.models.db import AuditReport
from compliance.models.schemas import ApiResponse, AuditReportResponse, FindingResponse, FindingStatus

router = APIRouter(prefix="/reports", tags=["reports"])


def _finding_status(s: str) -> FindingStatus:
    return FindingStatus.pass_ if s == "pass" else FindingStatus(s)


@router.get("/{report_id}")
async def get_report(
    report_id: uuid.UUID,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    report = await session.get(AuditReport, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    findings = [
        FindingResponse(
            rule_id=uuid.UUID(f["rule_id"]),
            rule_text=f["rule_text"],
            status=_finding_status(f["status"]),
            explanation=f["explanation"],
            suggestion=f.get("suggestion", ""),
            severity=f["severity"],
            guideline_reference=f["guideline_reference"],
        )
        for f in (report.findings or [])
    ]
    return ApiResponse(
        data=AuditReportResponse(
            id=report.id,
            job_id=report.job_id,
            overall_score=report.overall_score,
            verdict=report.verdict,
            summary=report.summary,
            findings=findings,
            created_at=report.created_at,
        )
    )


@router.get("")
async def list_reports(
    verdict: str | None = None,
    session: AsyncSession = Depends(lambda: None),
) -> ApiResponse:
    query = select(AuditReport).order_by(AuditReport.created_at.desc()).limit(50)
    if verdict:
        query = query.where(AuditReport.verdict == verdict)
    result = await session.execute(query)
    reports = result.scalars().all()
    return ApiResponse(data=[{"id": str(r.id), "verdict": r.verdict.value, "overall_score": r.overall_score, "created_at": r.created_at.isoformat()} for r in reports])
```

**Step 4: Complete `src/compliance/api/__init__.py`** with proper dependency injection

```python
from collections.abc import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from compliance.api.evaluate import router as evaluate_router
from compliance.api.guidelines import router as guidelines_router
from compliance.api.jobs import router as jobs_router
from compliance.api.reports import router as reports_router
from compliance.config import Settings
import compliance.api.evaluate as evaluate_mod
import compliance.api.guidelines as guidelines_mod
import compliance.api.jobs as jobs_mod
import compliance.api.reports as reports_mod


def create_app(
    cfg: Settings,
    session_factory: async_sessionmaker[AsyncSession],
) -> FastAPI:
    app = FastAPI(title="Brand Asset Compliance Service", version="0.1.0")

    async def get_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    # Override the placeholder Depends(lambda: None) with real session provider
    app.dependency_overrides[evaluate_mod.router.routes[0].dependencies[0].dependency] = get_session  # type: ignore
    # Simpler: override by function reference used in Depends
    # Since all routers use `Depends(lambda: None)` as placeholder, we use a shared dep function

    app.include_router(guidelines_router)
    app.include_router(evaluate_router)
    app.include_router(jobs_router)
    app.include_router(reports_router)

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"type": "about:blank", "title": "Internal Server Error", "detail": str(exc)},
        )

    return app
```

> **Implementation note on dependency injection:** The `Depends(lambda: None)` placeholder won't work with `dependency_overrides` because each lambda creates a new function object. Refactor all routers to import and use a single shared `get_session` sentinel:

```python
# src/compliance/api/deps.py
from sqlalchemy.ext.asyncio import AsyncSession


async def get_session() -> AsyncSession:
    """Placeholder — overridden by create_app via dependency_overrides."""
    raise RuntimeError("Session dependency not configured")
```

Then in each router: `session: AsyncSession = Depends(deps.get_session)`.

In `create_app`: `app.dependency_overrides[deps.get_session] = get_session`.

Update all 4 router files to use `from compliance.api import deps` and `Depends(deps.get_session)`.

**Step 5: Create `src/compliance/api/deps.py`** (as described above) and update all routers.

**Step 6: Create `src/compliance/main.py`**

```python
"""API entry point."""
import logging
from compliance.config import settings
from compliance.storage.database import get_engine, get_session_factory
from compliance.api import create_app

logging.basicConfig(level=settings.log_level)

engine = get_engine(settings.database_url)
session_factory = get_session_factory(engine)
app = create_app(settings, session_factory)


def run() -> None:
    import uvicorn
    uvicorn.run("compliance.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()
```

**Step 7: Run all tests**

```bash
uv run pytest tests/ -v --tb=short
```

Expected: All pass.

**Step 8: Run type checker and linter**

```bash
uv run ruff check src/ tests/
uv run ruff format src/ tests/
uv run pyright src/
```

Fix any reported issues before committing.

**Step 9: Commit**

```bash
git add src/compliance/api/ src/compliance/main.py tests/integration/test_reports_api.py
git commit -m "feat: reports API, complete app wiring, dependency injection"
```

---

## Task 17: End-to-End Smoke Test

**Files:**
- Create: `tests/integration/test_e2e_smoke.py`

**Step 1: Write the test**

```python
# tests/integration/test_e2e_smoke.py
"""Smoke test: register a guideline, verify API responds correctly throughout lifecycle."""
import uuid
import pytest


@pytest.mark.anyio
async def test_full_api_lifecycle(client) -> None:
    # 1. Register a guideline source
    create_resp = await client.post("/guidelines", json={
        "name": "Test Compliance Guide",
        "source_type": "url",
        "source_url": "https://example.com/brand-guidelines",
    })
    assert create_resp.status_code == 202
    guideline_id = create_resp.json()["data"]["id"]
    ingest_job_id = create_resp.json()["meta"]["job_id"]

    # 2. Poll the job — should be pending (workers not running in test)
    job_resp = await client.get(f"/jobs/{ingest_job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["data"]["status"] in {"pending", "running", "complete", "failed"}

    # 3. List guidelines — should include our new one
    list_resp = await client.get("/guidelines")
    assert list_resp.status_code == 200
    ids = [g["id"] for g in list_resp.json()["data"]]
    assert guideline_id in ids

    # 4. Get guideline by ID
    get_resp = await client.get(f"/guidelines/{guideline_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["data"]["name"] == "Test Compliance Guide"

    # 5. Submit evaluation (job will be pending — workers not running)
    eval_resp = await client.post("/evaluate", json={
        "asset_type": "text",
        "asset_content": "Use the Apple Pay button on your checkout page.",
        "guideline_ids": [guideline_id],
        "context": "mobile checkout",
    })
    assert eval_resp.status_code == 202
    eval_job_id = eval_resp.json()["meta"]["job_id"]

    # 6. Poll evaluation job
    eval_job_resp = await client.get(f"/jobs/{eval_job_id}")
    assert eval_job_resp.status_code == 200

    # 7. Reports list (empty — worker hasn't processed)
    reports_resp = await client.get("/reports")
    assert reports_resp.status_code == 200
```

**Step 2: Run the smoke test**

```bash
uv run pytest tests/integration/test_e2e_smoke.py -v
```

Expected: PASS

**Step 3: Run full test suite with coverage**

```bash
uv run coverage run -m pytest tests/ -v
uv run coverage report --fail-under=70
```

Expected: Coverage ≥ 70%, all tests pass.

**Step 4: Final commit**

```bash
git add tests/integration/test_e2e_smoke.py
git commit -m "test: end-to-end API smoke test covering full request lifecycle"
```

---

## Task 18: Local Dev Verification

**Step 1: Start PostgreSQL**

```bash
docker-compose up -d
```

Wait for it: `docker-compose logs -f postgres` until you see "database system is ready to accept connections".

**Step 2: Create test database**

```bash
docker exec -it <container_id> psql -U compliance -c "CREATE DATABASE compliance_test;"
```

**Step 3: Run migrations**

```bash
uv run alembic upgrade head
```

**Step 4: Start the API**

```bash
uv run uvicorn compliance.main:app --reload
```

Visit `http://localhost:8000/docs` — OpenAPI UI should load.

**Step 5: Start the worker (separate terminal)**

```bash
uv run python -m compliance.workers.main
```

Expected: "Starting workers..." log output.

**Step 6: Manual smoke test via curl**

```bash
# Register Apple Pay guidelines
curl -X POST http://localhost:8000/guidelines \
  -H "Content-Type: application/json" \
  -d '{"name":"Apple Pay Marketing","source_type":"url","source_url":"https://developer.apple.com/apple-pay/marketing/"}'

# Check job status (use job_id from response)
curl http://localhost:8000/jobs/<job_id>

# Once job completes, submit evaluation
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"asset_type":"html","asset_content":"<button style=\"height:32px\">Pay</button>","guideline_ids":["<guideline_id>"],"context":"checkout page"}'
```

**Step 7: Final commit**

```bash
git add .
git commit -m "docs: add local dev verification steps to plan"
```

---

## Summary

| Task | Files | Purpose |
|------|-------|---------|
| 1 | pyproject.toml, docker-compose.yml | Project scaffold |
| 2 | config.py | Pydantic Settings |
| 3 | models/db.py | SQLAlchemy ORM |
| 4 | models/schemas.py | Pydantic API schemas |
| 5 | storage/database.py, alembic/ | DB engine + migrations |
| 6 | storage/vectors.py | Embeddings + pgvector search |
| 7 | layers/base.py | Swappable layer ABCs |
| 8 | layers/ingestion/web.py | Web scraping |
| 9 | layers/ingestion/pdf.py | PDF parsing |
| 10 | layers/extraction/llm.py | LLM rule extraction |
| 11 | layers/evaluation/rag.py | RAG evaluation + scoring |
| 12 | workers/queue.py | PostgreSQL job queue |
| 13 | workers/{ingestion,extraction,evaluation,main}.py | Worker handlers |
| 14 | api/guidelines.py | Guidelines CRUD |
| 15 | api/{evaluate,jobs}.py | Evaluate + job status |
| 16 | api/{reports,deps}.py, main.py | Reports + app wiring |
| 17 | tests/integration/test_e2e_smoke.py | Smoke test |
| 18 | — | Local dev verification |
