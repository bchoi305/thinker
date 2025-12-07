from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from core.memory.schema import MemoryRecord
from core.config import PATHS, LAKE
import os


class MemoryLake:
    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base = Path(base_dir) if base_dir else PATHS.memory

    def _partition_dir(self, kind: str, date: str) -> Path:
        return self.base / f"kind={kind}" / f"date={date}"

    def append(self, records: Iterable[MemoryRecord]) -> List[str]:
        rows = [r.to_flat_row() for r in records]
        if not rows:
            return []
        kind = rows[0]["kind"]
        date = rows[0]["date"]
        for r in rows:
            if r["kind"] != kind or r["date"] != date:
                raise ValueError("All appended rows in a batch must share kind and date")

        try:
            import pyarrow as pa  # type: ignore
            cols = {
                "id": pa.string(),
                "kind": pa.string(),
                "timestamp": pa.string(),
                "ttl": pa.int64(),
                "src_uri": pa.string(),
                "src_collector": pa.string(),
                "src_license": pa.string(),
                "src_hash": pa.string(),
                "prov_transform": pa.string(),
                "prov_model": pa.string(),
                "tags": pa.string(),
                "content": pa.string(),
                "scores": pa.string(),
                "security": pa.string(),
                "human_feedback": pa.string(),
                "embeddings": pa.string(),
                "date": pa.string(),
            }
            table = pa.Table.from_pylist(rows, schema=pa.schema([(k, v) for k, v in cols.items()]))
            if LAKE.format == "delta":
                try:
                    from deltalake.writer import write_deltalake  # type: ignore
                    table_root = self.base / "delta"
                    table_root.mkdir(parents=True, exist_ok=True)
                    write_deltalake(str(table_root), table, mode="append", partition_by=["kind", "date"])  # type: ignore
                except Exception:
                    import pyarrow.parquet as pq  # type: ignore
                    part_dir = self._partition_dir(kind, date)
                    part_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
                    file_path = part_dir / f"part-{ts}.parquet"
                    with io.BytesIO() as sink:
                        pq.write_table(table, sink, compression="zstd")
                        file_path.write_bytes(sink.getvalue())
            else:
                import pyarrow.parquet as pq  # type: ignore
                part_dir = self._partition_dir(kind, date)
                part_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
                file_path = part_dir / f"part-{ts}.parquet"
                with io.BytesIO() as sink:
                    pq.write_table(table, sink, compression="zstd")
                    file_path.write_bytes(sink.getvalue())
        except Exception:
            part_dir = self._partition_dir(kind, date)
            part_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")
            file_path = part_dir / f"part-{ts}.jsonl"
            with file_path.open("a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        return [r["id"] for r in rows]

    def latest_rows(self, kind: Optional[str] = None, limit: int = 200) -> List[Dict]:
        base = PATHS.memory if self.base is None else self.base
        out: List[Dict] = []
        kinds = [p.name.split("=")[1] for p in base.glob("kind=*")] if kind is None else [kind]
        for k in kinds:
            dates = sorted([d.name.split("=")[1] for d in (base / f"kind={k}").glob("date=*")], reverse=True)
            for d in dates:
                part_dir = self._partition_dir(k, d)
                # JSONL fallback first
                files_jsonl = sorted(part_dir.glob("part-*.jsonl"), reverse=True)
                for fp in files_jsonl:
                    try:
                        with fp.open("r", encoding="utf-8") as f:
                            for line in f:
                                try:
                                    out.append(json.loads(line))
                                    if len(out) >= limit:
                                        return out
                                except Exception:
                                    continue
                    except Exception:
                        continue
                # Parquet scan (best-effort), can be disabled with THINKER_SKIP_PARQUET
                import os as _os
                if _os.environ.get("THINKER_SKIP_PARQUET", "0").lower() not in {"1", "true", "yes", "on"}:
                    try:
                        import pyarrow.parquet as pq  # type: ignore
                    except Exception:
                        continue
                    files_parquet = sorted(part_dir.glob("**/*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
                    for fp in files_parquet:
                        try:
                            # Use ParquetFile.read() which is more robust for single files than read_table
                            table = pq.ParquetFile(fp).read()
                            rows = table.to_pylist()
                            for row in rows:
                                norm = {}
                                norm["id"] = row.get("id")
                                norm["kind"] = row.get("kind", k)
                                norm["timestamp"] = row.get("timestamp") or row.get("ts")
                                norm["src_uri"] = row.get("src_uri")
                                norm["src_hash"] = row.get("src_hash")
                                norm["src_license"] = row.get("src_license") or row.get("license")
                                # Accept either content/content_json etc.
                                norm["content"] = row.get("content") or row.get("content_json")
                                norm["scores"] = row.get("scores") or row.get("scores_json")
                                norm["tags"] = row.get("tags")
                                out.append(norm)
                                if len(out) >= limit:
                                    return out
                        except Exception:
                            continue
        return out

# Convenience helper to write a single record dict to a Parquet dataset, matching a flat schema.
# Useful for simple bootstrapping paths that don't instantiate MemoryLake/MemoryRecord.
COMMON_FIELDS = [
    "id",
    "kind",
    "ts",
    "src_uri",
    "src_hash",
    "license",
    "parents",
    "model",
    "params_json",
    "content_json",
    "embed_vec",
    "scores_json",
    "tags",
    "pii",
    "hf_rating",
]


def write_record(base_dir: str | Path, rec: Dict) -> None:
    """Write a single record (dict) as a one-row Parquet dataset file.

    - base_dir: typically PATHS.memory
    - rec: dict shaped like MemoryRecord.new(...).model_dump() with nested source/provenance.
    """
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    date = datetime.now(timezone.utc).date().isoformat()
    kind = rec["kind"]
    path = os.path.join(str(base_dir), f"kind={kind}", f"date={date}")
    os.makedirs(path, exist_ok=True)
    table = pa.table({
        "id": [rec.get("id")],
        "kind": [kind],
        "ts": [rec.get("timestamp")],
        "src_uri": [(rec.get("source") or {}).get("uri")],
        "src_hash": [(rec.get("source") or {}).get("hash")],
        "license": [(rec.get("source") or {}).get("license")],
        "parents": [json.dumps((rec.get("provenance") or {}).get("parents", []))],
        "model": [(rec.get("provenance") or {}).get("model")],
        "params_json": [json.dumps((rec.get("provenance") or {}).get("params", {}))],
        "content_json": [json.dumps(rec.get("content", {}))],
        "embed_vec": [((rec.get("embeddings") or {}).get("text") or {}).get("vec")],
        "scores_json": [json.dumps(rec.get("scores", {}))],
        "tags": [json.dumps(rec.get("tags", []))],
        "pii": [((rec.get("security") or {}).get("pii", False))],
        "hf_rating": [((rec.get("human_feedback") or {}).get("rating"))],
    })
    pq.write_to_dataset(table, root_path=path, partition_cols=[])
