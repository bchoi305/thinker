from __future__ import annotations

import os
import json
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from core.agents.llm import ThinkerLLM
from core.memory.vector_index import LanceIndex
from core.config import PATHS
from core.memory.schema import MemoryRecord, Source, Provenance
from core.memory.lake import MemoryLake
from core.memory.pipeline import enrich_and_store
from datetime import datetime, timezone
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse


app = FastAPI()
_llm_error = None
try:
    thinker = ThinkerLLM()
except Exception as e:
    thinker = None  # LLM not ready; /health will report error
    _llm_error = str(e)
vec_index = LanceIndex(PATHS.vectors)
lake = MemoryLake()
app.mount("/ui", StaticFiles(directory="apps/ui", html=True), name="ui")

# Direct route alias for the UI in case StaticFiles mounting is blocked by trailing slash behavior
@app.get("/console", include_in_schema=False)
def console_root():
    return FileResponse("apps/ui/index.html")

# Simple API key protection for sensitive endpoints
API_KEY_NAME = "X-API-Key"
API_KEY = os.environ.get("THINKER_API_KEY")
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


def require_api_key(api_key: str | None = Depends(api_key_header)):
    """Require X-API-Key header when THINKER_API_KEY is set.

    If THINKER_API_KEY is unset, the check is disabled (open access).
    """
    if API_KEY:
        if not api_key or api_key != API_KEY:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")
    return True


class ChatRequest(BaseModel):
    query: str
    history: list[dict] = []  # List of {"role": "user"|"assistant", "content": "..."}


class ChatResponse(BaseModel):
    answer: str


class InterruptRequest(BaseModel):
    topics: list[str] | None = None
    seed_urls: list[str] | None = None
    note: str | None = None
    license_preference: list[str] | None = None
    source_policies: list[str] | None = None
    domains_whitelist: list[str] | None = None
    strength: float | None = None
    tags: list[str] | None = None


class InterruptResponse(BaseModel):
    ok: bool
    id: str


class MetaRequest(BaseModel):
    note: str
    tags: list[str] | None = None


class MetaResponse(BaseModel):
    ok: bool
    id: str


class Interrupt(BaseModel):
    command: str  # e.g., "focus robotics", "pause finance 6h"


class CommentRequest(BaseModel):
    target_id: str
    note: str
    tags: list[str] | None = None


class CommentResponse(BaseModel):
    ok: bool
    id: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        from core.embeddings import embed_text
        hits = vec_index.search_by_text(embed_text, req.query, k=5)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Embeddings not ready: {e}")

    ctx_parts = []
    for row in hits:
        kind = row.get("kind")
        mid = row.get("id")
        meta = row.get("meta") or {}
        src = meta.get("source")
        text = row.get("text")
        ctx_parts.append(f"[{kind} id={mid} src={src}] {text}")
    context = "\n".join(ctx_parts)

    # Format history
    history_text = ""
    for msg in req.history[-5:]:  # Limit to last 5 turns to save context
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            history_text += f"[USER] {content}\n"
        else:
            history_text += f"[ASSISTANT] {content}\n"

    # Use Llama-2 chat format [INST]...[/INST]
    # Use ChatML format for Qwen3
    prompt = f"""<|im_start|>system
You are Thinker, a helpful AI assistant.
Answer the user's question based on the provided context below.

IMPORTANT: You must ALWAYS think before you answer. 
Enclose your internal reasoning process inside <think> tags, like this:
<think>
... analysis of the question and context ...
</think>
Then provide your final answer to the user.

If the context doesn't contain the answer, you MAY answer using your own internal knowledge, BUT you must start your response with the tag "[INTERNAL_KNOWLEDGE]".
<|im_end|>
<|im_start|>user
[CONTEXT]
{context}

[HISTORY]
{history_text}

[USER QUESTION]
{req.query}
<|im_end|>
<|im_start|>assistant
"""
    # If the LLM isn't ready, fall back to returning context instead of erroring
    if thinker is None or getattr(thinker, "llm", None) is None:
        fallback = (
            "LLM not ready on server. Relevant context follows.\n\n" + context
            if context else "LLM not ready and no context found."
        )
        # Do not store failed chats as memories
        return ChatResponse(answer=fallback)

    try:
        # Generate
        answer = thinker.generate(prompt, stop=["[/INST]", "<|im_end|>"], max_tokens=1024)
    except Exception:
        answer = ""
        fallback = (
            "LLM not ready on server. Relevant context follows.\n\n" + context
            if context else "LLM not ready and no context found."
        )
        return ChatResponse(answer=fallback)

    # Check for internal knowledge fallback to trigger auto-learning
    if "[INTERNAL_KNOWLEDGE]" in answer:
        # Clean the tag for the user
        answer_display = answer.replace("[INTERNAL_KNOWLEDGE]", "").strip()
        # Create a preference memory to "provoke activity" on this topic
        # This tells the background loop to focus on this topic next time
        pref_rec = MemoryRecord.new(
            kind="preference",
            content={"command": f"Research: {req.query}", "note": "Auto-generated from chat gap"},
            source=Source(uri=None, collector="api.chat.auto", license=None, hash=None),
            provenance=Provenance(transform="auto_trigger", model="llama", params={}),
            tags=["preference", "auto_trigger"],
        )
        lake.append([pref_rec])
        print(f"    [+] Auto-triggered research for: {req.query}")
    else:
        answer_display = answer.strip()

    # Store chat Q&A as an episodic memory and index via pipeline (only on success)
    ts = datetime.now(timezone.utc).isoformat()
    rec_dict = {
        "id": None,  # let MemoryRecord.new generate id
        "kind": "episodic",
        "timestamp": ts,
        "ttl": None,
        "content": {
            "title": "chat",
            "summary": f"Q: {req.query}\nA: {answer_display[:4000]}",
            "quotes": [],
            "entities": [],
        },
        "source": {"uri": None, "collector": "api.chat", "license": None, "hash": None},
        "provenance": {"parents": [], "transform": "chat", "model": "llama", "params": {}},
        "embeddings": None,
        "scores": {},
        "tags": ["chat", "api"],
        "security": {"pii": False, "compliance": ["robots-ok"]},
        "human_feedback": {"rating": None, "notes": None},
    }

    def write_record(_base_path: str, pref: dict) -> None:
        mr = MemoryRecord.new(
            kind=pref.get("kind", "episodic"),
            content=pref.get("content", {}),
            source=Source(**(pref.get("source") or {})),
            provenance=Provenance(**(pref.get("provenance") or {})),
        )
        lake.append([mr])

    enrich_and_store(rec_dict, write_record)

    return ChatResponse(answer=answer_display)


@app.post("/interrupt", response_model=InterruptResponse)
def interrupt(req: InterruptRequest, _: bool = Depends(require_api_key)) -> InterruptResponse:
    content: dict = {}
    if req.topics is not None:
        content["topics"] = req.topics
    if req.seed_urls is not None:
        content["seed_urls"] = req.seed_urls
    if req.note is not None:
        content["note"] = req.note
    if req.license_preference is not None:
        content["license_preference"] = req.license_preference
    if req.source_policies is not None:
        content["source_policies"] = req.source_policies
    if req.domains_whitelist is not None:
        content["domains_whitelist"] = req.domains_whitelist
    if req.strength is not None:
        content["strength"] = req.strength
    tags = req.tags or ["preference", "interrupt"]

    rec = MemoryRecord.new(
        kind="preference",
        content=content,
        source=Source(uri=None, collector="api.interrupt", license=None, hash=None),
        provenance=Provenance(transform="interrupt", model="", params={}),
        tags=tags,
    )
    lake.append([rec])
    return InterruptResponse(ok=True, id=rec.id)


@app.get("/preferences")
def list_preferences(limit: int = 50):
    return lake.latest_rows(kind="preference", limit=limit)


@app.post("/meta", response_model=MetaResponse)
def post_meta(req: MetaRequest, _: bool = Depends(require_api_key)) -> MetaResponse:
    rec = MemoryRecord.new(
        kind="meta",
        content={"note": req.note},
        source=Source(uri=None, collector="api.meta", license=None, hash=None),
        provenance=Provenance(transform="reflect", model="", params={}),
        tags=(req.tags or ["meta", "api"]),
    )
    lake.append([rec])
    return MetaResponse(ok=True, id=rec.id)


@app.post("/comment", response_model=CommentResponse)
def post_comment(req: CommentRequest, _: bool = Depends(require_api_key)) -> CommentResponse:
    # Store a meta memory referencing a target memory by ID
    rec = MemoryRecord.new(
        kind="meta",
        content={"note": req.note, "ref": req.target_id},
        source=Source(uri=None, collector="api.comment", license=None, hash=None),
        provenance=Provenance(transform="comment", model="", params={}),
        tags=(req.tags or ["meta", "comment"]),
    )
    lake.append([rec])
    return CommentResponse(ok=True, id=rec.id)


@app.get("/health")
def health():
    llama_ok = thinker is not None and getattr(thinker, "llm", None) is not None
    llama_info = {
        "ok": llama_ok,
        "model_path": getattr(thinker, "model_path", None),
        "ctx_len": getattr(thinker, "ctx_len", None),
        "error": _llm_error,
    }
    # Lazy import embeddings to avoid importing torch at app import time
    try:
        from core.embeddings import get_embed_model  # local import
        em = get_embed_model()
        emb_info = {
            "ok": True,
            "name": getattr(em, "name_or_path", "unknown"),
            "device": str(getattr(em, "device", "unknown")),
        }
    except Exception as e:
        emb_info = {"ok": False, "error": str(e)}
    # Lazy import NLI to avoid importing transformers/torch at app import time
    try:
        from core.util.nli import get_nli_model_info  # local import
        nli_info = get_nli_model_info()
    except Exception as e:
        nli_info = {"ok": False, "error": str(e)}
    # Calculate memory size
    mem_size = 0
    try:
        root = PATHS.memory
        for p in root.rglob("*"):
            if p.is_file():
                mem_size += p.stat().st_size
    except Exception:
        pass

    status = "ok" if (llama_ok and emb_info.get("ok") and nli_info.get("ok")) else "degraded"
    return {
        "status": status, 
        "llama": llama_info, 
        "embeddings": emb_info, 
        "nli": nli_info,
        "memory": {"size_bytes": mem_size}
    }


@app.get("/memory")
def list_memory(
    kind: str | None = None,
    limit: int = 50,
    tag: str | None = None,
    date: str | None = None,
    domain: str | None = None,
    q: str | None = None,
    offset: int = 0,
    sort: str = "ts_desc",  # one of: ts_desc, ts_asc
):
    """List recent stored memories (best-effort JSONL scan).

    - kind: optional memory kind filter (episodic, semantic, ...)
    - limit: max number of rows to return
    - tag: optional comma-separated tag filter (any match)
    - date: optional YYYY-MM-DD partition date filter
    - domain: optional exact-match filter against source URI domain (e.g., arxiv.org)
    - q: optional case-insensitive substring search across content.summary (fallback to raw)
    """
    # Fetch more rows to allow filtering before truncation
    base_rows = lake.latest_rows(kind=kind, limit=max(limit * 10, 300))
    tagset = None
    if tag:
        tagset = {t.strip() for t in tag.split(",") if t.strip()}
    out = []
    for r in base_rows:
        if date:
            r_date = r.get("date") or (r.get("timestamp", "").split("T")[0] if r.get("timestamp") else None)
            if r_date != date:
                continue
        if domain:
            uri = r.get("src_uri") or ""
            host = None
            if uri:
                try:
                    from urllib.parse import urlparse
                    host = urlparse(uri).netloc
                except Exception:
                    host = None
            if (host or "") != domain:
                continue
        if tagset:
            tags_val = r.get("tags")
            if isinstance(tags_val, str):
                try:
                    tags_val = json.loads(tags_val)
                except Exception:
                    tags_val = []
            if isinstance(tags_val, list):
                if tagset.isdisjoint(set(map(str, tags_val))):
                    continue
        if q:
            qlow = q.lower()
            content_val = r.get("content")
            if isinstance(content_val, str):
                try:
                    content_obj = json.loads(content_val)
                except Exception:
                    content_obj = {}
            else:
                content_obj = content_val or {}
            hay = (content_obj.get("summary") or content_obj.get("raw") or "")
            if qlow not in hay.lower():
                continue
        out.append(r)
    # Sort
    def _ts(row):
        ts = row.get("timestamp") or row.get("date") or ""
        if hasattr(ts, "isoformat"):
            return ts.isoformat()
        return str(ts)

    reverse = True if sort == "ts_desc" else False
    out.sort(key=_ts, reverse=reverse)
    # Paginate via offset + limit
    start = max(0, int(offset))
    end = start + max(1, int(limit))
    return out[start:end]


@app.post("/interrupt_simple")
def interrupt_simple(i: Interrupt):
    # write a minimal "preference" memory that Planner reads
    rec = MemoryRecord.new(
        kind="preference",
        content={"preference": i.command},
        source=Source(uri=None, collector="api.interrupt", license=None, hash=None),
        provenance=Provenance(transform="interrupt", model="", params={}),
        tags=["preference", "interrupt"],
    )
    lake.append([rec])
    return {"ok": True, "id": rec.id}


@app.get("/memory_files")
def memory_files(limit: int = 50):
    # Minimal file browser: return Parquet files under the lake path
    import glob as _glob
    base = str(PATHS.memory)
    files = _glob.glob(f"{base}/kind=*/date=*/**/*.parquet", recursive=True)
    return {"files": files[:limit]}


class HealthResponse(BaseModel):
    status: str
    llama: dict
    embeddings: dict
    nli: dict


@app.get("/health", response_model=HealthResponse)
def health():
    llama_ok = thinker is not None and getattr(thinker, "llm", None) is not None
    llama_info = {
        "ok": llama_ok,
        "model_path": getattr(thinker, "model_path", None),
        "ctx_len": getattr(thinker, "ctx_len", None),
    }

    try:
        em = get_embed_model()
        emb_info = {
            "ok": True,
            "name": getattr(em, "name_or_path", "unknown"),
            "device": str(getattr(em, "device", "unknown")),
        }
    except Exception as e:
        emb_info = {"ok": False, "error": str(e)}

    nli_info = get_nli_model_info()

    overall_status = "ok" if (llama_ok and emb_info.get("ok") and nli_info.get("ok")) else "degraded"

    return HealthResponse(status=overall_status, llama=llama_info, embeddings=emb_info, nli=nli_info)
