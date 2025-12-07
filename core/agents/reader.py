from __future__ import annotations

from typing import Dict, Optional

import hashlib

try:
    import trafilatura  # type: ignore
except Exception:
    trafilatura = None

from core.memory.schema import MemoryRecord, Source, Provenance, SourceInfo
from datetime import datetime, timezone
import uuid


class Reader:
    def __init__(self, collector_name: str = "reader") -> None:
        self.collector_name = collector_name

    def parse(self, fetched: Dict) -> Optional[MemoryRecord]:
        text = fetched.get("text") or ""
        url = fetched.get("url")
        title = None
        summary = None
        if trafilatura and fetched.get("html"):
            try:
                art = trafilatura.extract(fetched["html"], include_comments=False, include_tables=False, with_metadata=True)
                if art:
                    title = art.get("title") if isinstance(art, dict) else None
                    text = art.get("text") if isinstance(art, dict) else text
            except Exception:
                pass
        if text:
            summary = text[:4000]
        src_hash = hashlib.sha256((url or "") .encode("utf-8") + text.encode("utf-8")).hexdigest()
        content = {
            "title": title,
            "summary": summary,
            "quotes": [],
            "entities": [],
            "raw_len": len(text or ""),
        }
        rec = MemoryRecord.new(
            kind="episodic",
            content=content,
            source=Source(uri=url, collector=self.collector_name, hash=src_hash),
            provenance=Provenance(transform="extract", model=""),
        )
        return rec


def make_episodic(doc: dict, model_name: str) -> dict:
    """Create an episodic MemoryRecord dict from a fetched document.

    doc expects keys: "url", "text", optionally "title".
    Returns a model_dump() dict suitable for pipeline/lake write helpers.
    """
    rec = MemoryRecord(
        id=str(uuid.uuid4()),
        kind="episodic",
        timestamp=datetime.now(timezone.utc),
        source=SourceInfo(uri=doc.get("url"), license=None, hash=None, collector="crawler:v1"),
        provenance=Provenance(parents=[], transform="extract", model=model_name, params={}),
        content={
            "title": doc.get("title"),
            "summary": (doc.get("text") or "")[:2000],
            "quotes": [],
            "entities": [],
        },
        tags=[],
    )
    return rec.model_dump()
