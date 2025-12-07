from __future__ import annotations

import json
from pathlib import Path
import os
from typing import Any, Dict, Iterable, List, Optional

from core.embeddings import embed_text


class LanceIndex:
    """LanceDB-based vector index using a Pydantic schema when available.

    API:
      - upsert(records): list of dicts having {id, kind, text, vector?, meta?}; if vector missing, it is computed.
      - search(query_text=None, embedding=None, k=5, kind=None): returns list of rows dicts.
      - search_by_text(embed_fn, query, k): helper to embed and search.
    """

    def __init__(self, base_dir: str | Path) -> None:
        self.base = Path(base_dir)
        self.base.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.base / "index.jsonl"
        self._use_lance = False
        self._table = None
        # Allow enabling LanceDB explicitly to avoid pydantic conflicts in some environments
        if os.environ.get("THINKER_USE_LANCEDB", "0") in {"1", "true", "yes", "on"}:
            try:
                import lancedb  # type: ignore

                self._use_lance = True
                self._ldb = lancedb.connect(str(self.base))
                if "memory" in self._ldb.table_names():
                    self._table = self._ldb.open_table("memory")
                else:
                    # Create with a minimal example row; LanceDB will infer schema
                    self._table = self._ldb.create_table(
                        "memory",
                        data=[{"id": "", "kind": "", "text": "", "vector": [0.0] * 1024, "meta": {}}],
                        mode="overwrite",
                    )
            except Exception:
                self._use_lance = False
                self._table = None

    def _ensure_vector(self, row: Dict[str, Any]) -> List[float]:
        vec = row.get("vector")
        if not vec and row.get("text"):
            try:
                vec = embed_text(row.get("text"))
            except Exception:
                vec = []
        # Coerce to length-1024 if possible (truncate/pad with zeros)
        if isinstance(vec, list):
            if len(vec) > 1024:
                vec = vec[:1024]
            elif len(vec) < 1024:
                vec = vec + [0.0] * (1024 - len(vec))
        return vec

    def upsert(self, records: Iterable[Dict[str, Any]]) -> int:
        rows_list: List[Dict[str, Any]] = []
        for r in records:
            row = dict(r)
            if not row.get("id") or not row.get("kind"):
                continue
            row.setdefault("meta", {})
            row["vector"] = self._ensure_vector(row)
            rows_list.append(row)
        if not rows_list:
            return 0
        if self._use_lance and self._table is not None:
            self._table.merge_insert(rows_list, on="id")
            return len(rows_list)
        # JSONL fallback with naive dedup by id
        existing: Dict[str, Dict[str, Any]] = {}
        if self.jsonl.exists():
            for line in self.jsonl.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    existing[rec.get("id")] = rec
                except Exception:
                    continue
        for r in rows_list:
            existing[r.get("id")] = r
        with self.jsonl.open("w", encoding="utf-8") as f:
            for rec in existing.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return len(rows_list)

    def search(self, query_text: Optional[str] = None, embedding: Optional[List[float]] = None, k: int = 5, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        if embedding is None and query_text is not None:
            try:
                embedding = embed_text(query_text)
            except Exception:
                embedding = []
        vector = embedding or []
        if isinstance(vector, list):
            if len(vector) > 1024:
                vector = vector[:1024]
            elif len(vector) < 1024:
                vector = vector + [0.0] * (1024 - len(vector))

        if self._use_lance and self._table is not None:
            try:
                q = self._table.search(vector).limit(k)
                if kind:
                    q = q.where(f"kind = '{kind}'")
                # Prefer to_list; fall back to Arrow
                try:
                    items = q.to_list()
                except Exception:
                    items = q.to_arrow().to_pylist()
                rows = [
                    {
                        "id": rec.get("id"),
                        "kind": rec.get("kind"),
                        "text": rec.get("text"),
                        "vector": rec.get("vector"),
                        "meta": rec.get("meta", {}),
                    }
                    for rec in items
                ]
                return rows
            except Exception:
                pass
        # JSONL fallback cosine similarity
        def _cosine(a: List[float], b: List[float]) -> float:
            import math
            if not a or not b or len(a) != len(b):
                return 0.0
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            if na == 0 or nb == 0:
                return 0.0
            return dot / (na * nb)

        if not self.jsonl.exists():
            return []
        scored: List[tuple[float, Dict[str, Any]]] = []
        for line in self.jsonl.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if kind and rec.get("kind") != kind:
                    continue
                score = _cosine(vector, rec.get("vector") or [])
                scored.append((score, rec))
            except Exception:
                continue
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:k]]

    def search_by_text(self, embed_fn, query: str, k: int = 5, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        try:
            vec = embed_fn(query)
        except Exception:
            vec = []
        return self.search(embedding=vec, k=k, kind=kind)
