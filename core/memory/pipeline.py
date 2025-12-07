from __future__ import annotations

from typing import Callable, Dict, Any
import os

from core.memory.vector_index import LanceIndex
from core.config import PATHS


vec_index = LanceIndex(PATHS.vectors)


def enrich_and_store(rec: Dict[str, Any], write_record: Callable[[str, Dict[str, Any]], None]) -> None:
    text = (
        (rec.get("content") or {}).get("summary")
        or (rec.get("content") or {}).get("claim")
        or (rec.get("content") or {}).get("procedure", "")
    )
    # First, persist memory (append-only)
    write_record(str(PATHS.memory), rec)
    # Then, upsert into the unified vector index (embedding computed internally if missing)
    if text:
        # PII and license filters for indexing
        security = rec.get("security") or {}
        if security.get("pii") is True:
            return
        allowed = os.environ.get("THINKER_INDEX_LICENSE_ALLOW", "").strip()
        if allowed:
            allowlist = {x.strip() for x in allowed.split(",") if x.strip()}
            license_name = ((rec.get("source") or {}).get("license") or "").strip()
            if license_name and license_name not in allowlist:
                return
        vec_index.upsert(
            [
                {
                    "id": rec.get("id"),
                    "kind": rec.get("kind"),
                    "text": text,
                    # no 'vector' field: the index will call embed_text
                    "meta": {
                        "tags": rec.get("tags", []),
                        "source": (rec.get("source") or {}).get("uri"),
                    },
                }
            ]
        )
