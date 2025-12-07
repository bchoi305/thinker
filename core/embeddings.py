from __future__ import annotations

import os
from typing import List

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore

_embed_model = None


def get_embed_model(name: str = "intfloat/e5-large-v2"):
    global _embed_model
    if _embed_model is None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed")
        device = os.environ.get("THINKER_EMBED_DEVICE", "mps")  # or "cpu"
        try:
            _embed_model = SentenceTransformer(name, device=device)
        except Exception:
            # Fallback to CPU if MPS not available
            _embed_model = SentenceTransformer(name, device="cpu")
    return _embed_model


def embed_text(text: str) -> List[float]:
    name = os.environ.get("THINKER_EMBED_MODEL", "intfloat/e5-large-v2")
    try:
        model = get_embed_model(name)
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()
    except Exception:
        # If MPS device fails due to OOM or runtime issue, fall back to CPU
        try:
            global _embed_model
            from sentence_transformers import SentenceTransformer  # type: ignore
            _embed_model = SentenceTransformer(name, device="cpu")
            vec = _embed_model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception:
            raise
