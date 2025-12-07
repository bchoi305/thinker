from __future__ import annotations

import shutil  # noqa: F401 (kept for parity with requested signature)
from dataclasses import dataclass

try:
    import psutil  # type: ignore
except Exception:
    psutil = None

from core.config import BUDGET as DEFAULT_BUDGET


@dataclass
class Budget:
    tokens_per_min: int
    max_ctx: int
    embed_qps: int
    nli_qps: int


def get_budget() -> Budget:
    if psutil is None:
        # Fallback to defaults when psutil is unavailable
        return Budget(tokens_per_min=DEFAULT_BUDGET.tokens_per_min, max_ctx=min(DEFAULT_BUDGET.max_ctx, 8192), embed_qps=int(DEFAULT_BUDGET.embed_qps), nli_qps=int(DEFAULT_BUDGET.nli_qps))
    mem = psutil.virtual_memory()
    free_gb = (mem.available / (1024 ** 3))
    if free_gb > 128:
        return Budget(tokens_per_min=180000, max_ctx=16384, embed_qps=40, nli_qps=10)
    if free_gb > 64:
        return Budget(tokens_per_min=120000, max_ctx=8192, embed_qps=25, nli_qps=6)
    return Budget(tokens_per_min=60000, max_ctx=4096, embed_qps=12, nli_qps=3)


# Backward-compatible wrapper used by orchestrator
@dataclass
class RuntimeBudget:
    tokens_per_min: int
    max_ctx: int


def compute_runtime_budget() -> RuntimeBudget:
    b = get_budget()
    return RuntimeBudget(tokens_per_min=b.tokens_per_min, max_ctx=b.max_ctx)
