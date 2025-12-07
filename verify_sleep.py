import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.synthesizer import Synthesizer

def verify_sleep():
    print("Verifying Sleep (Synthesizer)...")
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock Memories
    lake.latest_rows.return_value = [
        {"content": {"claim": "Apples are red."}},
        {"content": {"claim": "Bananas are yellow."}},
        {"content": {"claim": "Grapes are purple."}}
    ]
    
    # Mock LLM response
    llm.generate.return_value = "1. Fruits come in many colors.\n2. Plants produce diverse pigments."
    
    # Test Synthesizer
    synthesizer = Synthesizer(lake, llm)
    insights = synthesizer.consolidate()
    
    print(f"Synthesizer generated {len(insights)} insights:")
    for i in insights:
        print(f"- {i['content']['insight']}")
        
    if len(insights) == 2:
        print("Sleep verification successful.")
    else:
        print("Sleep verification failed.")

if __name__ == "__main__":
    verify_sleep()
