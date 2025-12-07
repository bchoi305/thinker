Thinker — Continuous, Resource‑Aware Knowledge Accumulation

Overview
- Local, continuous agents gather web info, distill insights, and store a reusable memory‑structured dataset.
- Memory kinds: working, episodic, semantic, procedural, meta, preference.
- Append‑only Parquet/JSONL lake with vector and graph indices; FastAPI for chat/memory/interrupt.

Repo Layout
- `core/config.py` — paths, LLM, and budget config (env‑driven).
- `core/memory/` — schema, lake (Parquet/Delta), vector (LanceDB), graph (SQLite), pipeline.
- `core/agents/` — planner, crawler(s), reader, thinker (agent), llm wrapper, curator.
- `core/scheduler/` — orchestrator and Prefect flow.
- `apps/api/main.py` — FastAPI endpoints: `/chat`, `/memory`, `/interrupt`, `/meta`, `/health`.
- `run_loop.py` — starts the orchestrator loop.
- `run_api.py` — starts the HTTP API service.

Quick Start
1) Install Python 3.12 and create a venv.
2) Install deps:
   - Core: `pip install fastapi uvicorn httpx trafilatura pyarrow lancedb psutil llama-cpp-python transformers sentence-transformers torch`
   - Optional: `pip install fastparquet`
3) Place a GGUF model at `models/model.gguf` or set `THINKER_MODEL` (`THINKER_LLAMA_MODEL` also supported).
4) Run services in two terminals:
   - Loop: `python run_loop.py`
- API:  `python run_api.py`

API
- `GET /memory?kind=semantic&limit=50` — list recent memories (best‑effort via JSONL fallback).
- `POST /interrupt` JSON body:
  `{ "topics": ["robotics safety"], "seed_urls": ["https://arxiv.org"], "note": "focus this week" }`
  Writes a `preference` memory to steer Planner.
- `POST /chat` JSON `{ "query": "..." }` — uses RAG (vector search + Thinker generation).
- `GET /health` — readiness and settings for LLM, embeddings, and NLI.

Auth
- Protects sensitive endpoints `/interrupt` and `/meta` with an API key when set.
- Set `THINKER_API_KEY=your_secret` and include header `X-API-Key: your_secret`.

Data Locations (default)
- Ground truth lake: `data/memory/kind=<kind>/date=YYYY-MM-DD/part-*.parquet` (JSONL fallback).
- Vector index: `data/vector/index.jsonl` (LanceDB if installed).
- Graph edges: `data/graph/edges.sqlite`.

Environment Variables
- `THINKER_ROOT` project root (default: CWD)
- `THINKER_DATA_DIR` data dir name (default: `data`)
- `THINKER_MODEL` GGUF path (default: `models/model.gguf`) — fallback: `THINKER_LLAMA_MODEL`
- `THINKER_CTX_SIZE` context window (default: 8192)
- `THINKER_TOKENS_PER_MIN` token budget per min (default: 150000)
- `THINKER_EMBED_QPS`, `THINKER_NLI_QPS` throughput hints
- `THINKER_EMBED_MODEL` embedding model (default: `intfloat/e5-large-v2`)
- `THINKER_NLI_MODEL` NLI model (default: `roberta-large-mnli`)
 - Llama.cpp runtime tuning:
   - `THINKER_THREADS` (default: 8)
   - `THINKER_BATCH` (default: 1024)
   - `THINKER_GPU_LAYERS` (default: -1, offload all to Metal)
   - `THINKER_FLASH_ATTN` (default: true)
   - `THINKER_LOGITS_ALL` (default: false)
   - `THINKER_STOP` (comma-separated; default: `</think>`)

Notes
- The lake is append‑only; modules avoid destructive updates.
- If PyArrow/LanceDB are missing, JSONL fallbacks allow basic operation.
- Curator/Thinker are minimal stubs to be iteratively improved.
