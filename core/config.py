import os
from pathlib import Path
from dataclasses import dataclass
import os as _os


@dataclass
class Paths:
    root: Path
    data: Path
    memory: Path
    vectors: Path
    graphs: Path


def env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def build_paths() -> Paths:
    root = Path(env_str("THINKER_ROOT", os.getcwd()))
    data = root / env_str("THINKER_DATA_DIR", "data")
    memory = data / "memory"
    vectors = data / "vector"
    graphs = data / "graph"
    return Paths(root=root, data=data, memory=memory, vectors=vectors, graphs=graphs)


@dataclass
class LLMConfig:
    model_path: str = os.environ.get("THINKER_MODEL", os.environ.get("THINKER_LLAMA_MODEL", "models/model.gguf"))
    ctx_size: int = int(os.environ.get("THINKER_CTX_SIZE", "8192"))
    temperature: float = float(os.environ.get("THINKER_TEMP", "0.3"))
    top_p: float = float(os.environ.get("THINKER_TOP_P", "0.95"))
    # Tokenization/CPU-side threads: cap at 12 to avoid diminishing returns on macOS
    n_threads: int = int(os.environ.get("THINKER_THREADS", str(min(12, _os.cpu_count() or 12))))
    n_batch: int = int(os.environ.get("THINKER_BATCH", "1024"))
    n_gpu_layers: int = int(os.environ.get("THINKER_GPU_LAYERS", "-1"))
    flash_attn: bool = os.environ.get("THINKER_FLASH_ATTN", "true").lower() in {"1", "true", "yes", "on"}
    logits_all: bool = os.environ.get("THINKER_LOGITS_ALL", "false").lower() in {"1", "true", "yes", "on"}
    stop: list[str] = tuple(x.strip() for x in os.environ.get("THINKER_STOP", "</think>").split(",") if x.strip())
    rope_scaling_type: str = os.environ.get("THINKER_ROPE_SCALING_TYPE", "")  # e.g., "yarn"


@dataclass
class EmbedConfig:
    model_name: str = os.environ.get("THINKER_EMBED_MODEL", "intfloat/e5-large-v2")


@dataclass
class NLIConfig:
    model_name: str = os.environ.get("THINKER_NLI_MODEL", "roberta-large-mnli")


@dataclass
class Budget:
    tokens_per_min: int = int(os.environ.get("THINKER_TOKENS_PER_MIN", "150000"))
    max_ctx: int = int(os.environ.get("THINKER_MAX_CTX", "8192"))
    embed_qps: float = float(os.environ.get("THINKER_EMBED_QPS", "10"))
    nli_qps: float = float(os.environ.get("THINKER_NLI_QPS", "2"))


PATHS = build_paths()
LLM = LLMConfig()
EMBED = EmbedConfig()
NLI = NLIConfig()
BUDGET = Budget()


@dataclass
class LakeConfig:
    format: str = os.environ.get("THINKER_LAKE_FORMAT", "parquet").lower()


LAKE = LakeConfig()
