import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from core.memory.lake import MemoryLake, write_record
from core.config import PATHS

def verify_steering():
    print("Starting steering verification...")
    
    # 1. Inject a preference memory (simulating an interrupt)
    lake = MemoryLake()
    cmd = "Focus on photosynthesis"
    pref_rec = {
        "id": str(uuid.uuid4()),
        "kind": "preference",
        "content": {"command": cmd, "note": "User interrupt"},
        "source": {"collector": "api.interrupt"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tags": ["preference", "interrupt"]
    }
    write_record(PATHS.memory, pref_rec)
    print(f"[+] Injected interrupt: {cmd}")
    
    # 2. Monitor loop.log for the injection message
    print("[>] Monitoring loop.log for 60 seconds...")
    start_time = time.time()
    found_injection = False
    found_crawl = False
    
    while time.time() - start_time < 60:
        try:
            with open("loop.log", "r") as f:
                logs = f.read()
                
            if f"Injecting question: {cmd}" in logs:
                if not found_injection:
                    print("[+] Found injection log!")
                    found_injection = True
                    
            if "https://en.wikipedia.org/w/index.php?search=Focus+on+photosynthesis" in logs:
                 if not found_crawl:
                    print("[+] Found Wikipedia crawl URL!")
                    found_crawl = True
            
            if found_injection and found_crawl:
                print("[SUCCESS] Steering verified!")
                return
                
        except FileNotFoundError:
            pass
            
        time.sleep(2)
        
    print("[FAIL] Steering verification timed out.")

if __name__ == "__main__":
    verify_steering()
