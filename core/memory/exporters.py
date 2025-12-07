from __future__ import annotations

import json
import gzip
from pathlib import Path
from typing import Iterable, Literal, Optional

from core.memory.schema import MemoryRecord


ExportMode = Literal["rag-jsonl", "sft-jsonl"]


class Exporter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def export(self, records: Iterable[MemoryRecord], mode: ExportMode, *, license_filter: Optional[str] = None,
               exclude_pii: bool = True) -> Path:
        if mode == "rag-jsonl":
            path = self.out_dir / "rag.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for r in records:
                    if exclude_pii and r.security.pii:
                        continue
                    if license_filter and (r.source.license or "") != license_filter:
                        continue
                    text = r.content.get("summary") or r.content.get("raw") or json.dumps(r.content, ensure_ascii=False)
                    meta = {
                        "id": r.id,
                        "kind": r.kind,
                        "timestamp": r.timestamp,
                        "tags": r.tags,
                        "src": r.source.__dict__,
                    }
                    f.write(json.dumps({"text": text, "metadata": meta}, ensure_ascii=False) + "\n")
            return path
        elif mode == "sft-jsonl":
            path = self.out_dir / "sft.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for r in records:
                    if r.kind not in ("semantic", "procedural"):
                        continue
                    if exclude_pii and r.security.pii:
                        continue
                    if license_filter and (r.source.license or "") != license_filter:
                        continue
                    instruction = r.content.get("topic") or "Generalize"
                    output = r.content.get("raw") or json.dumps(r.content, ensure_ascii=False)
                    row = {"instruction": instruction, "input": "", "output": output}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return path
        else:
            raise ValueError(f"Unsupported mode: {mode}")


# Lightweight gzip exporters for dict-style records
def to_rag_jsonl(records: Iterable[dict], out_gz: str | Path) -> None:
    """Write RAG JSONL gzip file from iterable of dict records.

    Each record expects keys: id, kind, content, source, tags (optional).
    """
    with gzip.open(str(out_gz), "wt", encoding="utf-8") as f:
        for r in records:
            content = r.get("content") or {}
            source = r.get("source") or {}
            text = content.get("summary") or content.get("claim") or content.get("procedure", "")
            meta = {
                "id": r.get("id"),
                "kind": r.get("kind"),
                "source": source.get("uri"),
                "tags": r.get("tags", []),
            }
            f.write(json.dumps({"text": text, "metadata": meta}, ensure_ascii=False) + "\n")


def to_sft_triples(records: Iterable[dict], out_gz: str | Path) -> None:
    """Convert semantic/procedural dict records to SFT triples in gzip JSONL.

    Row: {instruction, input, output}
    """
    with gzip.open(str(out_gz), "wt", encoding="utf-8") as f:
        for r in records:
            if r.get("kind") not in ("semantic", "procedural"):
                continue
            content = r.get("content") or {}
            sample = {
                "instruction": "Answer based on memory.",
                "input": content.get("topic", ""),
                "output": content.get("claim") or content.get("procedure", ""),
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
