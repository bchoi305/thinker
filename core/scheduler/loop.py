from prefect import flow, task
from core.scheduler.budget import get_budget
from core.agents.thinker import ThinkerLLM
from core.memory.lake import write_record
from core.config import PATHS
from core.agents.crawler import crawl_concurrent
from core.agents.reader import make_episodic
import uuid, os, json, asyncio
from datetime import datetime, timezone
from pathlib import Path

try:
    import tomllib as toml  # py3.11+
except Exception:
    import tomli as toml  # type: ignore


@task
def plan(budget):
    # Load crawl config
    cfg_path = Path("configs/crawl.toml")
    seed_urls = ["https://example.com/"]
    concurrency = 2
    pages_per_day = 200
    if cfg_path.exists():
        try:
            with cfg_path.open("rb") as f:
                cfg = toml.load(f)
            seed_urls = cfg.get("seed_urls") or seed_urls
            concurrency = int(cfg.get("concurrency") or concurrency)
            pages_per_day = int(cfg.get("pages_per_day") or pages_per_day)
        except Exception:
            pass
    # Read crawl state
    state_path = PATHS.data / "crawler_state.json"
    pages_left = pages_per_day
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        if state_path.exists():
            st = json.loads(state_path.read_text())
            if st.get("date") == today:
                pages_left = max(0, pages_per_day - int(st.get("count", 0)))
    except Exception:
        pass
    # Limit batch size to a reasonable window (e.g., up to remaining pages)
    to_crawl = seed_urls[: pages_left]
    tasks = []
    if to_crawl:
        tasks.append({"type": "gather", "urls": to_crawl, "concurrency": concurrency})
    # Always include a think task to distill recent items
    tasks.append({"type": "think", "goal": "Summarize new items into semantic claims"})
    return tasks


@task
def gather_task(urls, model_name, concurrency: int = 2):
    # Crawl concurrently and build episodic records
    try:
        docs = asyncio.run(crawl_concurrent(urls, concurrency=concurrency))
    except Exception:
        docs = []
    recs = []
    for d in docs:
        try:
            recs.append(make_episodic({"url": d.get("url"), "text": d.get("text"), "title": None}, model_name))
        except Exception:
            continue
    # Update crawl state
    state_path = PATHS.data / "crawler_state.json"
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        st = {"date": today, "count": 0}
        if state_path.exists():
            st_loaded = json.loads(state_path.read_text())
            if st_loaded.get("date") == today:
                st["count"] = int(st_loaded.get("count", 0))
        st["count"] += len(recs)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(st))
    except Exception:
        pass
    return recs


@task
def think_task(goal, model: ThinkerLLM):
    text = model.run(f"<sys>You are Thinker. Distill facts.</sys>\nUser goal: {goal}\n</think>")
    rec = {
        "id": str(uuid.uuid4()),
        "kind": "semantic",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": {"uri": None, "collector": "thinker"},
        "provenance": {"parents": [], "transform": "distill", "model": "thinker", "params": {}},
        "content": {"topic": "demo", "claim": text, "evidence": [], "contradictions": []},
        "embeddings": None,
        "scores": {"credibility": 0.7, "coherence": 0.8},
        "tags": ["demo"],
    }
    return [rec]


@flow(name="thinker-loop")
def thinker_loop():
    budget = get_budget()
    model = ThinkerLLM(
        model_path=os.environ.get("THINKER_MODEL", "models/model.gguf"),
        ctx_len=budget.max_ctx,
        n_gpu_layers=-1,
        threads=8,
        batch=1024,
    )
    tasks = plan(budget)
    for t in tasks:
        if t["type"] == "gather":
            for rec in gather_task(t.get("urls", []), "thinker", t.get("concurrency", 2)):
                write_record(PATHS.memory, rec)
        elif t["type"] == "think":
            for rec in think_task(t["goal"], model):
                write_record(PATHS.memory, rec)


if __name__ == "__main__":
    thinker_loop()
