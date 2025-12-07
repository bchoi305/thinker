from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


KIND_VALUES = {"working", "episodic", "semantic", "procedural", "meta", "preference"}


class Embedding(BaseModel):
    model: str
    vec: List[float]


class Source(BaseModel):
    uri: Optional[str] = None
    collector: Optional[str] = None
    license: Optional[str] = None
    hash: Optional[str] = None

# Backwards-compatible alias
SourceInfo = Source


class Provenance(BaseModel):
    parents: List[str] = Field(default_factory=list)
    transform: str = "raw"
    model: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)


class MemoryRecord(BaseModel):
    id: str
    kind: str
    timestamp: datetime
    ttl: Optional[int] = None
    source: Source = Field(default_factory=Source)
    provenance: Provenance
    content: Dict[str, Any]
    embeddings: Optional[Dict[str, Embedding]] = None
    scores: Dict[str, float] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    security: Dict[str, Any] = Field(default_factory=lambda: {"pii": False, "compliance": ["robots-ok"]})
    human_feedback: Dict[str, Any] = Field(default_factory=lambda: {"rating": None, "notes": None})

    @staticmethod
    def new(kind: str, content: Dict[str, Any], *, ttl: Optional[int] = None, source: Optional[Source] = None,
            provenance: Optional[Provenance] = None, tags: Optional[List[str]] = None) -> "MemoryRecord":
        if kind not in KIND_VALUES:
            raise ValueError(f"invalid kind: {kind}")
        return MemoryRecord(
            id=str(uuid.uuid4()),
            kind=kind,
            timestamp=datetime.now(timezone.utc),
            content=content,
            ttl=ttl,
            source=source or Source(),
            provenance=provenance or Provenance(),
            tags=tags or [],
        )

    def to_flat_row(self) -> Dict[str, Any]:
        emb_json = None
        if self.embeddings is not None:
            try:
                emb_json = {k: v.model_dump() for k, v in self.embeddings.items()}
            except Exception:
                emb_json = self.embeddings
        return {
            "id": self.id,
            "kind": self.kind,
            "timestamp": self.timestamp.isoformat(),
            "ttl": self.ttl,
            "src_uri": self.source.uri,
            "src_collector": self.source.collector,
            "src_license": self.source.license,
            "src_hash": self.source.hash,
            "prov_transform": self.provenance.transform,
            "prov_model": self.provenance.model,
            "tags": json.dumps(self.tags, ensure_ascii=False),
            "content": json.dumps(self.content, ensure_ascii=False),
            "scores": json.dumps(self.scores, ensure_ascii=False),
            "security": json.dumps(self.security, ensure_ascii=False),
            "human_feedback": json.dumps(self.human_feedback, ensure_ascii=False),
            "embeddings": json.dumps(emb_json, ensure_ascii=False) if emb_json is not None else None,
            "date": self.timestamp.isoformat().split("T")[0],
        }

    @staticmethod
    def from_flat_row(row: Dict[str, Any]) -> "MemoryRecord":
        def parse_json(val: Optional[str], default: Any):
            if not val:
                return default
            try:
                return json.loads(val)
            except Exception:
                return default

        content = parse_json(row.get("content"), {})
        scores = parse_json(row.get("scores"), {})
        security = parse_json(row.get("security"), {"pii": False, "compliance": []})
        hf = parse_json(row.get("human_feedback"), {"rating": None, "notes": None})
        tags = parse_json(row.get("tags"), [])
        emb_json = parse_json(row.get("embeddings"), None)
        emb: Optional[Dict[str, Embedding]] = None
        if isinstance(emb_json, dict):
            try:
                emb = {k: Embedding(**v) for k, v in emb_json.items()}
            except Exception:
                emb = None
        ts_str = row.get("timestamp") or datetime.now(timezone.utc).isoformat()
        try:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except Exception:
            ts = datetime.now(timezone.utc)
        return MemoryRecord(
            id=row["id"],
            kind=row["kind"],
            timestamp=ts,
            content=content,
            ttl=row.get("ttl"),
            source=Source(
                uri=row.get("src_uri"),
                collector=row.get("src_collector"),
                license=row.get("src_license"),
                hash=row.get("src_hash"),
            ),
            provenance=Provenance(
                transform=row.get("prov_transform") or "",
                model=row.get("prov_model") or "",
            ),
            embeddings=emb,
            scores=scores,
            tags=tags,
            security=security,
            human_feedback=hf,
        )
