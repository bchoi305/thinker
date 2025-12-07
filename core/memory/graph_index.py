from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

from core.config import PATHS


@dataclass
class Edge:
    edge_id: str
    src_id: str
    rel: str
    dst_id: str
    weight: float


class GraphIndex:
    def __init__(self, db_path: Path | None = None) -> None:
        base = PATHS.graphs
        base.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path or (base / "edges.sqlite")
        self._conn = sqlite3.connect(self.db_path)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS edges (
                edge_id TEXT PRIMARY KEY,
                src_id TEXT NOT NULL,
                rel TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                weight REAL NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_src ON edges(src_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dst ON edges(dst_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rel ON edges(rel);")
        self._conn.commit()

    def upsert(self, edges: Iterable[Edge]) -> int:
        cur = self._conn.cursor()
        items = [(e.edge_id, e.src_id, e.rel, e.dst_id, e.weight) for e in edges]
        cur.executemany(
            """
            INSERT INTO edges(edge_id, src_id, rel, dst_id, weight)
            VALUES(?,?,?,?,?)
            ON CONFLICT(edge_id) DO UPDATE SET src_id=excluded.src_id, rel=excluded.rel,
                dst_id=excluded.dst_id, weight=excluded.weight
            """,
            items,
        )
        self._conn.commit()
        return len(items)

    def neighbors(self, node_id: str, rel: str | None = None, limit: int = 50) -> List[Tuple[str, float]]:
        cur = self._conn.cursor()
        if rel:
            cur.execute(
                "SELECT dst_id, weight FROM edges WHERE src_id=? AND rel=? ORDER BY weight DESC LIMIT ?",
                (node_id, rel, limit),
            )
        else:
            cur.execute(
                "SELECT dst_id, weight FROM edges WHERE src_id=? ORDER BY weight DESC LIMIT ?",
                (node_id, limit),
            )
        return [(r[0], float(r[1])) for r in cur.fetchall()]

