import os
import json
from pathlib import Path
from typing import Optional

try:
    import llama_cpp
    from llama_cpp import Llama
except Exception:  # pragma: no cover - optional at import time
    llama_cpp = None  # type: ignore
    Llama = None  # type: ignore


def _default_model_path() -> str:
    """Resolve a default model path, preferring env and core.config.

    Order:
      1) THINKER_MODEL env var
      2) core.config.LLM.model_path
      3) models/model.gguf (relative to CWD)
    """
    env_path = os.getenv("THINKER_MODEL")
    if env_path:
        return env_path
    try:
        from core.config import LLM as LLM_CFG  # local import to avoid hard dependency at import time
        if getattr(LLM_CFG, "model_path", None):
            return str(LLM_CFG.model_path)
    except Exception:
        pass
    return "models/model.gguf"


class ThinkerLLM:
    def __init__(
        self,
        model_path: Optional[str] | None = None,
        ctx_len: int = 8192,
        *,
        n_threads: int = 8,
        n_batch: int = 1024,
        n_gpu_layers: int = -1,
        flash_attn: bool = True,
        logits_all: bool = False,
        stop_tokens: Optional[list[str]] = None,
    ):
        self.model_path = model_path or _default_model_path()
        self.ctx_len = ctx_len
        self._init_kwargs = dict(
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            n_batch=n_batch,
            logits_all=logits_all,
            flash_attn=flash_attn,
        )
        # Optional RoPE scaling (e.g., "yarn") if model supports it
        # Optional RoPE scaling (e.g., "yarn") if model supports it
        rope_type = os.environ.get("THINKER_ROPE_SCALING_TYPE", "").strip().lower()
        if rope_type and llama_cpp:
            # Map string to llama.cpp enum
            mapping = {
                "none": llama_cpp.LLAMA_ROPE_SCALING_TYPE_NONE,
                "linear": llama_cpp.LLAMA_ROPE_SCALING_TYPE_LINEAR,
                "yarn": llama_cpp.LLAMA_ROPE_SCALING_TYPE_YARN,
                "unspecified": llama_cpp.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
            }
            if rope_type in mapping:
                self._init_kwargs["rope_scaling_type"] = mapping[rope_type]
            else:
                # Fallback or warning? For now, ignore unknown types to avoid crashes
                pass
        if Llama is None:
            raise RuntimeError("llama-cpp-python is not installed or failed to import")
        # Early check for a usable path to provide clearer errors
        mp = Path(self.model_path)
        if not mp.exists():
            raise RuntimeError(f"Model path does not exist: {mp}")
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=self.ctx_len,
            **self._init_kwargs,
        )
        self._stop_tokens = stop_tokens or ["</think>"]

    def generate(self, prompt: str, temp: float = 0.3, top_p: float = 0.9, max_tokens: int = 512, stop: Optional[list[str]] = None, tools: Optional[list[dict]] = None) -> str:
        # If tools are provided, inject instructions into the prompt
        if tools:
            tool_desc = "\n".join([f"- {t['name']}: {t.get('description', '')} Args: {json.dumps(t.get('inputSchema', {}))}" for t in tools])
            
            # Check if prompt already has a system block, if so inject there, otherwise prepend
            tool_sys = (
                "\n\n[TOOLS]\n"
                "You have access to the following tools:\n"
                f"{tool_desc}\n\n"
                "To use a tool, you MUST use this format:\n"
                "[TOOL_CALL: tool_name(arg1=\"value\", arg2=123)]\n"
                "Stop generating after the tool call.\n"
            )
            
            # Simple injection strategy: Insert before the first user instruction or at start
            if "[INST]" in prompt:
                prompt = prompt.replace("[INST]", f"[INST]{tool_sys}", 1)
            else:
                prompt = tool_sys + prompt
                
        out = self.llm.create_completion(
            prompt=prompt,
            temperature=temp,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop or self._stop_tokens,
        )
        return out["choices"][0]["text"]

    def ensure_ctx_len(self, ctx_len: int) -> None:
        """Reinitialize LLM with a larger context if required.

        Keeps the current instance if ctx_len <= existing.
        """
        if ctx_len <= self.ctx_len:
            return
        # Reinitialize with larger context
        self.ctx_len = ctx_len
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=self.ctx_len,
            **self._init_kwargs,
        )
