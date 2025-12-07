import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.reflector import Reflector

def verify_reflector():
    print("Verifying Reflector...")
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock data for Reflector
    # It looks for 'episodic' memories
    lake.latest_rows.return_value = [
        {"content": {"summary": "Article about AI safety."}},
        {"content": {"summary": "Paper on reinforcement learning."}}
    ]

    # Mock LLM response
    llm.generate.return_value = "1. What are the risks of AI?\n2. How does RL improve over time?\n3. Is AI safe?"
    
    # Test Reflector
    reflector = Reflector(lake, llm)
    questions = reflector.reflect()
    
    print(f"Reflector generated {len(questions)} questions:")
    for q in questions:
        print(f"- {q['content']['question']}")
        
    if len(questions) == 3:
        print("Reflector verification successful.")
    else:
        print("Reflector verification failed: Incorrect number of questions.")

if __name__ == "__main__":
    verify_reflector()
