
import os
import sys
from pathlib import Path

print("--- System Verification ---")

# 1. Check Embeddings
print("[*] Checking Embeddings (sentence-transformers)...")
try:
    from core.embeddings import get_embed_model
    # This might download the model if not present, which is fine
    print("    Import successful.")
except ImportError:
    print("    [!] FAILED: sentence-transformers not installed.")
except Exception as e:
    print(f"    [!] Error: {e}")

# 2. Check LLM Dependencies
print("[*] Checking LLM Dependencies (llama-cpp-python)...")
try:
    import llama_cpp
    print("    Import successful.")
except ImportError:
    print("    [!] FAILED: llama-cpp-python not installed.")

# 3. Check Model File
print("[*] Checking Model File...")
model_path = Path("models/model.gguf")
if model_path.exists():
    size = model_path.stat().st_size
    if size < 1024 * 1024: # Less than 1MB
        print(f"    [!] WARNING: models/model.gguf exists but is very small ({size} bytes).")
        print("        This is likely a dummy file. You need a real GGUF model.")
    else:
        print(f"    [OK] Model file found ({size / (1024*1024):.2f} MB).")
else:
    print("    [!] WARNING: models/model.gguf not found.")
    print("        You need to place a GGUF model at this path.")

print("\n--- Summary ---")
print("If imports are OK, you just need a valid model file to run.")
