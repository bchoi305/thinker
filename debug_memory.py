import sys
import os
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.memory.lake import MemoryLake
from core.config import PATHS

def debug_memory():
    print(f"Checking memory at: {PATHS.memory}")
    lake = MemoryLake()
    
    # List all kinds
    base = PATHS.memory
    kinds = [p.name for p in base.glob("kind=*")]
    print(f"Found kinds: {kinds}")
    
    for k in kinds:
        kind_name = k.split("=")[1]
        print(f"\n--- Loading kind: {kind_name} ---")
        try:
            rows = lake.latest_rows(kind=kind_name, limit=5)
            print(f"Loaded {len(rows)} rows.")
            for r in rows:
                print(f"  - ID: {r.get('id')} | Date: {r.get('timestamp')}")
        except Exception as e:
            print(f"Error loading {kind_name}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    debug_memory()
