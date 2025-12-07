
import json
from pathlib import Path
from core.memory.lake import MemoryLake
from core.config import PATHS

def check():
    print("--- Checking Interrupt State ---")
    state_path = PATHS.data / "interrupt_state.json"
    if state_path.exists():
        print(f"State file exists: {state_path}")
        print(f"Content: {state_path.read_text()}")
    else:
        print("State file does NOT exist.")

    print("\n--- Checking Latest Preference ---")
    lake = MemoryLake()
    prefs = lake.latest_rows(kind="preference", limit=5000)
    print(f"Total preferences found: {len(prefs)}")
    
    # Check for duplicates
    content_counts = {}
    for p in prefs:
        c = json.dumps(p.get("content"), sort_keys=True)
        content_counts[c] = content_counts.get(c, 0) + 1
    
    print("\nTop 5 Duplicate Contents:")
    sorted_counts = sorted(content_counts.items(), key=lambda x: x[1], reverse=True)
    for c, count in sorted_counts[:5]:
        print(f"Count: {count} | Content: {c[:100]}...")

if __name__ == "__main__":
    check()
