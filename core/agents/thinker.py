from __future__ import annotations

from typing import List, Optional

from core.config import LLM as LLM_CFG, PATHS
from core.memory.schema import MemoryRecord, Provenance
from core.memory.vector_index import LanceIndex
from core.embeddings import embed_text as core_embed_text
from core.agents.llm import ThinkerLLM as _InnerThinkerLLM


class Thinker:
    def __init__(self, model_path: Optional[str] = None, *, vector_index: Optional[LanceIndex] = None, embedder: Optional[object] = None):
        self.model_path = model_path or LLM_CFG.model_path
        self.llm: Optional[_InnerThinkerLLM] = None
        try:
            self.llm = _InnerThinkerLLM(
                model_path=self.model_path,
                ctx_len=LLM_CFG.ctx_size,
                n_threads=LLM_CFG.n_threads,
                n_batch=LLM_CFG.n_batch,
                n_gpu_layers=LLM_CFG.n_gpu_layers,
                flash_attn=LLM_CFG.flash_attn,
                logits_all=LLM_CFG.logits_all,
                stop_tokens=list(LLM_CFG.stop),
            )
        except Exception:
            self.llm = None
        self.vindex = vector_index or LanceIndex(PATHS.vectors)

    def embed_text(self, text: str) -> Optional[List[float]]:
        try:
            return core_embed_text(text)
        except Exception:
            return None

    def rag_context(self, query: str, k: int = 5) -> str:
        results = self.vindex.search_by_text(core_embed_text, query, k=k)
        chunks: List[str] = []
        for rec in results:
            chunks.append(f"[{rec.get('id','?')}] {rec.get('text','')}")
        return "\n".join(chunks)

    def generate_semantic(self, topic: str, notes: str) -> MemoryRecord:
        prompt = f"""
You are a careful analyst. Topic: {topic}
Context:\n{notes}\n
Derive a concise claim with evidence IDs, list contradictions if any.
Return as JSON with fields: topic, claim, evidence (list of IDs), contradictions (list of IDs).
"""
        text_out = "{\"topic\": \"%s\", \"claim\": \"%s\", \"evidence\": [], \"contradictions\": []}" % (topic, notes[:120].replace('"',''))
        if self.llm is not None:
            try:
                text_out = self.llm.generate(
                    prompt=prompt,
                    temp=LLM_CFG.temperature,
                    top_p=LLM_CFG.top_p,
                    max_tokens=512,
                    stop=list(LLM_CFG.stop),
                )
            except Exception:
                pass
        content = {
            "topic": topic,
            "raw": text_out,
        }
        rec = MemoryRecord.new(kind="semantic", content=content, provenance=Provenance(transform="distill", model="llama"))
        return rec

    def generate_answer(self, query: str, k: int = 5) -> str:
        context = self.rag_context(query, k=k)
        if not context:
            return f"I don't have context yet. You asked: {query}"
        prompt = f"""
You are a concise assistant. Use the context to answer the question.

Question: {query}
Context:
{context}

Answer in 1-2 paragraphs and cite evidence IDs like [id].
"""
        out_text = """Based on the retrieved context, here is a concise answer."""
        if self.llm is not None:
            try:
                out_text = self.llm.generate(
                    prompt=prompt,
                    temp=LLM_CFG.temperature,
                    top_p=LLM_CFG.top_p,
                    max_tokens=512,
                    stop=list(LLM_CFG.stop),
                )
            except Exception:
                pass
        return out_text


# Compatibility shim matching the requested minimalist ThinkerLLM signature
try:
    from llama_cpp import Llama as _RawLlama  # type: ignore
except Exception:
    _RawLlama = None  # type: ignore


class ThinkerLLM:
    def __init__(self, model_path, ctx_len=8192, n_gpu_layers=-1, threads=8, batch=1024):
        # Prefer using the inner wrapper when available to keep consistency
        try:
            self._inner = _InnerThinkerLLM(
                model_path=model_path,
                ctx_len=ctx_len,
                n_gpu_layers=int(n_gpu_layers),
                n_threads=int(threads),
                n_batch=int(batch),
                flash_attn=True,
                logits_all=False,
            )
            self.llm = self._inner.llm
        except Exception:
            if _RawLlama is None:
                raise
            self._inner = None
            self.llm = _RawLlama(
                model_path=model_path,
                n_ctx=ctx_len,
                n_gpu_layers=n_gpu_layers,
                n_threads=threads,
                n_batch=batch,
                logits_all=False,
                flash_attn=True,
                rope_scaling_type=0,
            )

    def run(self, prompt, temp=0.3, top_p=0.9, max_tokens=512, tools=None, stop=None):
        return self.generate(prompt, temp, top_p, max_tokens, stop, tools)

    def generate(self, prompt, temp=0.3, top_p=0.9, max_tokens=512, stop=None, tools=None):
        if self._inner is not None:
            return self._inner.generate(prompt=prompt, temp=temp, top_p=top_p, max_tokens=max_tokens, stop=stop, tools=tools)
        out = self.llm.create_completion(prompt=prompt, temperature=temp, top_p=top_p, max_tokens=max_tokens, stop=stop or ["</think>"])
        return out["choices"][0]["text"]
