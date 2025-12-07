#!/usr/bin/env bash
set -euo pipefail

# Using current environment (ai38). Skipping venv creation.

# 1) System deps
xcode-select --install || true
brew update
brew install cmake pkg-config uv python@3.12 node jq sqlite duckdb

# 2) Python env (keep current venv; just ensure uv available)
command -v uv >/dev/null 2>&1 || pip install uv

# 3) Core Python libs (Metal-friendly)
uv pip install --upgrade pip wheel
uv pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
# MPS is built-in on macOS wheels (no CUDA). Enable with torch.set_default_device("mps").

# 4) LLM + embeddings + infra
uv pip install llama-cpp-python==0.3.2  # uses Metal by default on Apple Silicon
uv pip install sentence-transformers==3.2.1 transformers==4.45.2
uv pip install lancedb==0.9.0 pyarrow==17.0.0 fastparquet==2024.5.0
uv pip install prefect==2.19.9 pydantic==2.9.2 uvicorn==0.30.6 fastapi==0.115.5
uv pip install trafilatura==1.8.1 readability-lxml==0.8.1
uv pip install beautifulsoup4==4.12.3 httpx==0.27.2
uv pip install scikit-learn==1.5.2 numpy==2.1.3
uv pip install rapidfuzz==3.10.0 simhash==2.1.2
uv pip install thefuzz==0.22.1
uv pip install python-dotenv==1.0.1 tomli==2.0.1
uv pip install sentencepiece==0.2.0
uv pip install nltk==3.9.1 spacy==3.8.2
uv pip install "spacy[cuda11x]" --no-deps || true # harmless on mac; keeps extras optional
uv pip install onnxruntime==1.19.2  # NLI alt path if desired

# 5) Optional Playwright (JS-rendering pages)
uv pip install playwright==1.49.0
python -m playwright install chromium

echo "Done. Using current env. Set THINKER_MODEL to your GGUF path."
