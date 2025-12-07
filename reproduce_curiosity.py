import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.curiosity import Curiosity

def test_curiosity():
    print("Testing Curiosity...")
    
    # Mock Lake
    lake = MagicMock()
    # Mock recent memories
    lake.latest_rows.return_value = [
        {"content": {"claim": "The sky is blue due to Rayleigh scattering."}},
        {"content": {"claim": "Water boils at 100 degrees Celsius."}}
    ]
    
    # Mock LLM
    llm = MagicMock()
    # Mock LLM response
    llm.generate.return_value = "1. 0 - Novelty reason\n2. 1 - Importance reason"
    
    curiosity = Curiosity(lake, llm)
    
    questions = [
        {"content": {"question": "Why is the sky blue?"}},
        {"content": {"question": "What is the boiling point of water?"}},
        {"content": {"question": "What is the capital of France?"}}
    ]
    
    try:
        prioritized = curiosity.prioritize(questions, limit=3)
        print("Prioritized questions:")
        for q in prioritized:
            print(q)
        print("Success!")
    except Exception as e:
        print(f"Crash detected: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_curiosity()
