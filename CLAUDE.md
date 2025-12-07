# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Thinker is a continuous, resource-aware knowledge accumulation system with local agents that gather web information, distill insights, and store structured memory datasets. The system uses multiple memory types (working, episodic, semantic, procedural, meta, preference) with append-only Parquet/JSONL lake storage, vector/graph indices, and a FastAPI service for chat/memory/interrupt capabilities.

## Build and Development Commands

### Setup
```bash
# Install dependencies (Python 3.12+ required)
pip install fastapi uvicorn httpx trafilatura pyarrow lancedb psutil llama-cpp-python transformers sentence-transformers torch prefect deltalake

# Optional Playwright for advanced crawling
pip install playwright

# macOS-specific bootstrap (if available)
bash scripts/bootstrap_macos.sh
```

### Environment Configuration
- Copy `.env.example` to `.env` and configure as needed
- Set `PYTHONPATH=.` before running any scripts
- Place a GGUF model at `models/model.gguf` or set `THINKER_MODEL` env var

### Running Services
```bash
# Run orchestrator loop (continuous crawl + think)
python run_loop.py

# Run FastAPI service (serves on :8000)
python run_api.py

# Run both in development mode
bash scripts/run_dev.sh
```

### Testing
```bash
# Run tests with pytest (if tests exist)
PYTHONPATH=. pytest -q
```

## Architecture

### Core Components

**Memory System (`core/memory/`)**
- `schema.py` — `MemoryRecord` class with 6 memory kinds, Pydantic models for Source/Provenance/Embedding
- `lake.py` — Append-only Parquet/JSONL storage organized by `kind=<kind>/date=YYYY-MM-DD/part-*.parquet`
- `vector_index.py` — LanceDB vector index for semantic search (JSONL fallback if LanceDB unavailable)
- `graph_index.py` — SQLite-based graph edges for entity relationships
- `pipeline.py` — Enrichment pipeline that adds embeddings and stores records via `enrich_and_store()`

**Agents (`core/agents/`)**
- `planner.py` — Plans tasks based on crawl config, daily budgets, and preference memories
- `crawler.py` — Concurrent web crawling using httpx/trafilatura (main implementation)
- `crawler_playwright.py` — Alternative Playwright-based crawler for JavaScript-heavy sites
- `reader.py` — Parses crawled content into episodic memories via `make_episodic()`
- `thinker.py` — LLM agent that distills facts into semantic claims (uses ThinkerLLM)
- `curator.py` — Quality assessment and filtering of memories
- `llm.py` — Wrapper around llama-cpp-python for local LLM inference (ThinkerLLM class)

**Scheduler (`core/scheduler/`)**
- `loop.py` — Main orchestrator that continuously runs plan → gather → think cycles
- `budget.py` — Token budget tracking and QPS limiting for LLM/embeddings/NLI
- `prefect_flow.py` — Prefect-based flow implementation of the thinker loop
- `runner.py` — Alternative runner implementations

**Configuration (`core/`)**
- `config.py` — Central config for paths, LLM settings, embeddings, NLI, and budgets (all env-driven)
- `embeddings.py` — Embedding model initialization and text embedding functions
- `util/` — Text processing, PII detection, NLI helpers

**API (`apps/api/`)**
- `main.py` — FastAPI service with endpoints:
  - `POST /chat` — RAG-based chat using vector search + LLM generation
  - `POST /interrupt` — Create preference memories to steer the planner
  - `GET /memory` — List/filter stored memories with pagination
  - `POST /meta` — Store meta-reflection memories
  - `POST /comment` — Add comments to existing memories
  - `GET /health` — System health check for LLM/embeddings/NLI
  - `GET /preferences` — List preference memories
  - `/ui` — Static UI served from `apps/ui/`

### Data Flow

1. **Planner** reads configs/preferences → generates gather/think tasks
2. **Crawler** fetches URLs concurrently → **Reader** parses into episodic records
3. **Pipeline** adds embeddings → **Lake** appends to Parquet partitions
4. **Vector/Graph** indices updated for retrieval
5. **Thinker** periodically distills episodics → semantic claims
6. **API** serves chat queries via vector search + LLM generation

### Memory Record Structure

All data flows through `MemoryRecord.new()` which creates records with:
- `id` (UUID), `kind` (one of 6 types), `timestamp`, `ttl`
- `content` (dict varying by kind)
- `source` (uri, collector, license, hash)
- `provenance` (parents, transform, model, params)
- `embeddings`, `scores`, `tags`, `security`, `human_feedback`

### Append-Only Lake Design

- Never destructively update existing records
- All writes go through `core.memory.lake.write_record()` or `MemoryLake.append()`
- Partitioned by `kind` and `date` for efficient scanning
- JSONL fallback if Parquet dependencies unavailable

## Key Coding Patterns

### Creating Memory Records
```python
from core.memory.schema import MemoryRecord, Source, Provenance

rec = MemoryRecord.new(
    kind="episodic",  # or semantic, preference, etc.
    content={"title": "...", "summary": "..."},
    source=Source(uri="https://...", collector="crawler"),
    provenance=Provenance(transform="parse", model="reader"),
    tags=["web", "arxiv"]
)
```

### Writing to Lake
```python
from core.memory.lake import MemoryLake
lake = MemoryLake()
lake.append([rec1, rec2, rec3])
```

### Using the Pipeline
```python
from core.memory.pipeline import enrich_and_store
from core.memory.lake import write_record
from core.config import PATHS

rec_dict = {...}  # dict with kind, content, source, provenance
enrich_and_store(rec_dict, lambda path, data: write_record(PATHS.memory, data))
```

### Vector Search
```python
from core.memory.vector_index import LanceIndex
from core.embeddings import embed_text
from core.config import PATHS

vec_index = LanceIndex(PATHS.vectors)
hits = vec_index.search_by_text(embed_text, "robotics safety", k=5)
```

### LLM Generation
```python
from core.agents.llm import ThinkerLLM
thinker = ThinkerLLM()  # reads from config
answer = thinker.generate("Summarize...", temp=0.3, max_tokens=512)
```

## Configuration and Environment

### Critical Environment Variables
- `THINKER_MODEL` — Path to GGUF model file (default: `models/model.gguf`)
- `THINKER_API_KEY` — API key for `/interrupt`, `/meta`, `/comment` endpoints (optional)
- `THINKER_CTX_SIZE` — LLM context window (default: 8192)
- `THINKER_EMBED_MODEL` — Embedding model (default: `intfloat/e5-large-v2`)
- `THINKER_NLI_MODEL` — NLI model (default: `roberta-large-mnli`)
- `THINKER_LAKE_FORMAT` — Lake format: `parquet` or `jsonl` (default: `parquet`)
- `THINKER_TOKENS_PER_MIN` — Token budget per minute (default: 150000)
- `THINKER_GPU_LAYERS` — GPU layers to offload (default: -1 for all)

### Config Files
- `.env` — Local environment overrides
- `configs/crawl.toml` — Crawler settings (seed_urls, concurrency, pages_per_day)
- `configs/model.local.toml` — Model-specific configs

## Important Constraints

### Always Follow These Rules
1. **Never destructively modify lake data** — Lake is append-only
2. **All writes via `MemoryLake.append()` or `write_record()`** — Never write Parquet directly
3. **Use `core.config` for all paths** — No hardcoded paths
4. **Memory records must use valid kinds** — One of: working, episodic, semantic, procedural, meta, preference
5. **Set PYTHONPATH=.** — Required for absolute imports from project root
6. **Respect budget limits** — Check `core.scheduler.budget.get_budget()` before heavy operations
7. **Handle missing dependencies gracefully** — Code supports fallbacks (e.g., JSONL if Parquet unavailable)
8. **Protected endpoints require API key** — `/interrupt`, `/meta`, `/comment` need `X-API-Key` header when `THINKER_API_KEY` set

### Dependency Injection
- Agents accept config/paths via `core.config` imports, not constructor params
- Use lazy imports for torch/transformers to avoid slow startup times
- Mock LLM/embeddings in tests

### Error Handling
- Expect network failures in crawlers — use try/except and continue
- Vector/graph indices may not be ready — provide fallbacks
- LLM may fail to load — API should degrade gracefully (see `/chat` fallback)

## API Usage Examples

### Chat Query
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest robotics safety papers?"}'
```

### Create Preference (Interrupt)
```bash
curl -X POST http://localhost:8000/interrupt \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your_secret" \
  -d '{"topics": ["robotics safety"], "seed_urls": ["https://arxiv.org"], "note": "focus this week"}'
```

### List Memories
```bash
# All memories
curl "http://localhost:8000/memory?limit=50"

# Filter by kind
curl "http://localhost:8000/memory?kind=semantic&limit=20"

# Filter by date and tags
curl "http://localhost:8000/memory?date=2025-01-15&tag=arxiv,robotics"

# Search content
curl "http://localhost:8000/memory?q=safety&limit=10"
```

### Health Check
```bash
curl http://localhost:8000/health
```

## Adding New Agents

1. Create `core/agents/my_agent.py`
2. Expose a class that accepts config from `core.config`
3. Write `MemoryRecord`s via `core.memory.lake.write_record()`
4. Use vector/graph helpers for retrieval
5. Respect scheduler budgets and QPS limits from `core.config.BUDGET`
6. Add to orchestrator in `core/scheduler/loop.py` if needed

## Testing Approach

- Place tests in `tests/` mirroring package structure (`test_*.py`)
- Use temp dirs for lake/vector indices — don't touch production data
- Mock LLMs/embeddings via dependency injection
- Run with `PYTHONPATH=. pytest -q`
- Focus on parsers, schedulers, memory writes, API endpoints
