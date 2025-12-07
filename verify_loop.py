import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.curiosity import Curiosity
from core.agents.reasoner import Reasoner
from core.memory.lake import MemoryLake

def verify_integration():
    print("Verifying Integration...")
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock data for Curiosity
    lake.latest_rows.side_effect = lambda kind, limit: [
        {"content": {"claim": "Claim 1"}},
        {"content": {"claim": "Claim 2"}}
    ] if kind == "semantic" else []

    # Mock LLM responses
    # First call for Curiosity, Second for Reasoner
    llm.generate.side_effect = [
        "1. 0 - Novelty reason\n2. 1 - Importance reason",
        "1. If X, then Y, because Z (long enough hypothesis).\n2. If A, then B, because C (also long enough hypothesis)."
    ]
    
    # Test Curiosity
    print("Running Curiosity...")
    curiosity = Curiosity(lake, llm)
    questions = [{"content": {"question": "Q1"}}, {"content": {"question": "Q2"}}]
    prioritized = curiosity.prioritize(questions)
    print(f"Curiosity returned {len(prioritized)} questions.")
    
    # Test Reasoner
    print("Running Reasoner...")
    reasoner = Reasoner(lake, llm)
    hypotheses = reasoner.reason()
    print(f"Reasoner returned {len(hypotheses)} hypotheses.")
    
    print("Integration verification complete.")

if __name__ == "__main__":
    verify_integration()
