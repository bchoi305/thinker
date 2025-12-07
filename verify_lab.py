import sys
import os
import json
from unittest.mock import MagicMock
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.lab import Lab
from core.config import PATHS

def verify_lab():
    print("Verifying Lab...")
    
    # Clean up old experiments
    work_dir = PATHS.data / "lab"
    if work_dir.exists():
        for f in work_dir.glob("experiment_*.py"):
            f.unlink()
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock LLM response for code generation
    llm.generate.return_value = "```python\nprint('Hello from Lab')\nprint(10 + 20)\n```"
    
    # Mock Hypotheses
    hypotheses = [
        {"id": "h1", "content": {"hypothesis": "Python can do math."}}
    ]
    
    # Test Lab
    lab = Lab(lake, llm)
    results = lab.conduct_experiments(hypotheses)
    
    print(f"Lab completed {len(results)} experiments.")
    
    for res in results:
        print(f"Result Status: {res['content']['status']}")
        print(f"Output: {res['content']['output']}")
        
    if len(results) == 1 and "30" in results[0]["content"]["output"]:
        print("Lab verification successful.")
    else:
        print("Lab verification failed.")

if __name__ == "__main__":
    verify_lab()
