# Repository Guidelines

## Project Structure & Module Organization
- `core/` — engine code.
  - `core/agents/` planner, crawler(s), reader, thinker, LLM wrapper.
  - `core/memory/` lake (Parquet/JSONL), schema, vector/graph indices.
  - `core/scheduler/` orchestrator loop and budget controls.
  - `core/config.py` env‑driven paths, model and budget settings.
- `apps/api/` — FastAPI service exposing `/chat`, `/memory`, `/interrupt`, `/meta`, `/health`.
- `apps/ui/` — lightweight static UI.
- `configs/` — runtime configs (e.g., `crawl.toml`, `model.local.toml`).
- `data/` — runtime outputs (append‑only lake + indices). Do not commit models or generated data.
- `scripts/` — bootstrap and dev helpers.

## Build, Test, and Development Commands
- Setup (venv recommended): `pip install -U pip wheel` then install deps per README or run `bash scripts/bootstrap_macos.sh` (macOS).
- Env: `export PYTHONPATH=.` and copy `.env.example` to `.env` as needed.
- Run orchestrator: `python run_loop.py` (continuous crawl + think).
- Run API: `python run_api.py` (serves FastAPI on `:8000`).
- Dev both: `bash scripts/run_dev.sh` (starts loop in background, then API).

## Coding Style & Naming Conventions
- Python 3.12+, PEP 8, 4‑space indentation, 88–100 col soft limit.
- Names: files/modules `snake_case.py`, classes `PascalCase`, functions/vars `snake_case`.
- Type hints required in `core/`; prefer small, pure helpers. Handle failures gracefully (fallbacks already common in repo).
- Imports: absolute from project root (e.g., `from core.memory.lake import write_record`).
- Config: read from `core.config` (no hard‑coded paths or secrets).

## Testing Guidelines
- Framework: pytest (add if missing). Place tests under `tests/` mirroring package paths; name `test_*.py`.
- Run: `PYTHONPATH=. pytest -q`.
- Avoid network and filesystem mutation in unit tests. Use temp dirs for lake/vector. Mock LLMs/embeddings; inject dependencies via constructors.
- Aim for focused tests around parsers, schedulers, and memory writes.

## Commit & Pull Request Guidelines
- Commits: use imperative, scoped messages, e.g., `core/memory: fix lake write flush`.
- PRs: include summary, motivation, linked issues, run/verify steps, config/env changes, and data migration notes. Add API examples (curl) or UI screenshots when relevant.

## Security & Configuration Tips
- Use `.env` for secrets; set `THINKER_API_KEY` to protect `/interrupt` and `/meta`.
- Model path via `THINKER_MODEL`; data dir via `THINKER_DATA_DIR`. Never commit models or secrets.
- Lake is append‑only: write via `core.memory.lake.write_record` and avoid destructive updates.

## Agent‑Specific Instructions
- New agents live in `core/agents/<name>.py`; expose a `ClassName` and accept config/paths via `core.config`.
- For persistence, write `MemoryRecord`s only through `core.memory.lake`; for retrieval, prefer vector/graph helpers. Respect scheduler budgets and QPS limits.
