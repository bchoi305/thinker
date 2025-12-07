from __future__ import annotations

import hashlib
from typing import Iterable, List, Optional

from core.memory.schema import MemoryRecord
from core.memory.graph_index import GraphIndex, Edge
from core.config import NLI as NLI_CFG

try:
    from transformers import pipeline  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    pipeline = None  # type: ignore

try:
    from core.util.nli import nli_relation as deberta_nli_relation  # type: ignore
except Exception:  # pragma: no cover
    deberta_nli_relation = None  # type: ignore


class Curator:
    def __init__(self) -> None:
        self._nli = None
        if deberta_nli_relation is None and pipeline is not None:
            # Only build a generic pipeline if the dedicated helper is not available
            try:
                self._nli = pipeline("text-classification", model=NLI_CFG.model_name, return_all_scores=True)
            except Exception:
                self._nli = None

    @staticmethod
    def fingerprint(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def deduplicate(self, records: Iterable[MemoryRecord]) -> List[MemoryRecord]:
        seen = set()
        out: List[MemoryRecord] = []
        for r in records:
            key = None
            if r.kind == "episodic":
                key = self.fingerprint((r.source.uri or "") + (r.content.get("summary") or ""))
            elif r.kind in ("semantic", "procedural"):
                key = self.fingerprint((r.content.get("topic") or "") + (r.content.get("raw") or ""))
            if key and key not in seen:
                seen.add(key)
                out.append(r)
        return out

    @staticmethod
    def near_duplicate(a: str, b: str) -> bool:
        if not a or not b or fuzz is None:
            return False
        try:
            return fuzz.token_set_ratio(a, b) > 95
        except Exception:
            return False

    @staticmethod
    def should_promote(scores: dict) -> bool:
        # Promotion thresholds: credibility >= 0.7 and coherence >= 0.75
        s = scores or {}
        return (s.get("credibility", 0.5) >= 0.7) and (s.get("coherence", 0.7) >= 0.75)

    def relate_claims(self, claim_a: MemoryRecord, claim_b: MemoryRecord) -> Optional[str]:
        """Return SUPPORTED_BY, CONTRADICTS, or None using NLI.

        Prefers the DeBERTa helper if available; otherwise falls back to a generic pipeline.
        """
        a_text = (claim_a.content.get("claim") or claim_a.content.get("raw") or "").strip()
        b_text = (claim_b.content.get("claim") or claim_b.content.get("raw") or "").strip()
        if not a_text or not b_text:
            return None
        try:
            if deberta_nli_relation is not None:
                rel = deberta_nli_relation(a_text, b_text)
                if rel == "ENTAILMENT":
                    return "SUPPORTED_BY"
                if rel == "CONTRADICTION":
                    return "CONTRADICTS"
                return None
            elif self._nli is not None:
                res = self._nli([{"text": a_text, "text_pair": b_text}])[0]
                scores = {s["label"].upper(): float(s["score"]) for s in res}
                if scores.get("ENTAILMENT", 0.0) >= 0.7:
                    return "SUPPORTED_BY"
                if scores.get("CONTRADICTION", 0.0) >= 0.7:
                    return "CONTRADICTS"
                return None
        except Exception:
            return None
        return None

    def build_relations(self, semantic_records: List[MemoryRecord], graph: GraphIndex, *, threshold: float = 0.7) -> int:
        if not semantic_records:
            return 0
        
        try:
            from rapidfuzz import fuzz  # type: ignore
        except Exception:
            fuzz = None
        edges: List[Edge] = []
        # Pairwise (quadratic) for a small recent window; for large sets, sample.
        for i in range(len(semantic_records)):
            a = semantic_records[i]
            for j in range(i + 1, len(semantic_records)):
                b = semantic_records[j]
                rel = self.relate_claims(a, b)
                if rel == "SUPPORTED_BY":
                    edges.append(Edge(edge_id=self.fingerprint(a.id + "->" + b.id + "#supports"), src_id=a.id, rel="SUPPORTED_BY", dst_id=b.id, weight=1.0))
                elif rel == "CONTRADICTS":
                    edges.append(Edge(edge_id=self.fingerprint(a.id + "->" + b.id + "#contradicts"), src_id=a.id, rel="CONTRADICTS", dst_id=b.id, weight=1.0))
        return graph.upsert(edges) if edges else 0
