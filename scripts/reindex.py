#!/usr/bin/env python3
"""
Reindex existing memory into the unified vector index.

Usage examples:
  PYTHONPATH=. python scripts/reindex.py --limit 2000
  PYTHONPATH=. python scripts/reindex.py --kinds episodic,semantic --limit 10000

Requirements:
  - sentence-transformers, torch, Pillow, scipy (for embeddings)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Iterable, List, Optional

from core.config import PATHS
from core.memory.lake import MemoryLake
from core.memory.vector_index import LanceIndex


def _content_text(row: Dict[str, Any]) -> Optional[str]:
    content_val = row.get("content")
    if isinstance(content_val, str):
        try:
            content = json.loads(content_val)
        except Exception:
            content = {}
    else:
        content = content_val or {}
    if not isinstance(content, dict):
        return None
    return content.get("summary") or content.get("claim") or content.get("procedure")


def iter_index_rows(rows: Iterable[Dict[str, Any]], kinds: Optional[set[str]] = None) -> Iterable[Dict[str, Any]]:
    for r in rows:
        if kinds and r.get("kind") not in kinds:
            continue
        text = _content_text(r)
        if not text:
            continue
        yield {
            "id": r.get("id"),
            "kind": r.get("kind"),
            "text": text,
            "meta": {
                "tags": r.get("tags"),
                "source": r.get("src_uri"),
            },
        }


def reindex(limit: int, kinds: Optional[List[str]], batch_size: int = 500) -> int:
    lake = MemoryLake()
    idx = LanceIndex(PATHS.vectors)
    rows = lake.latest_rows(limit=max(limit * 5, 1000))
    kindset = set(map(str.strip, kinds)) if kinds else None
    to_upsert: List[Dict[str, Any]] = []
    total = 0
    for row in iter_index_rows(rows, kindset):
        to_upsert.append(row)
        if len(to_upsert) >= batch_size:
            total += idx.upsert(to_upsert)
            to_upsert.clear()
        if total >= limit:
            break
    if to_upsert and total < limit:
        total += idx.upsert(to_upsert)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Reindex existing memory into vector index")
    ap.add_argument("--limit", type=int, default=5000, help="Max number of items to index")
    ap.add_argument("--kinds", type=str, default="", help="Comma-separated kinds to include (e.g., episodic,semantic)")
    ap.add_argument("--batch-size", type=int, default=500, help="Upsert batch size")
    args = ap.parse_args()

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()] or None

    # Ensure vector dir exists
    os.makedirs(PATHS.vectors, exist_ok=True)
    count = reindex(limit=args.limit, kinds=kinds, batch_size=args.batch_size)
    print(f"Indexed {count} items into {PATHS.vectors}")


if __name__ == "__main__":
    main()

