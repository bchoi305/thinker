import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.critic import Critic

def verify_critic():
    print("Verifying Critic...")
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock Hypotheses
    hypotheses = [
        {"id": "h1", "content": {"hypothesis": "All swans are white."}},
        {"id": "h2", "content": {"hypothesis": "The earth is flat."}}
    ]

    # Mock LLM response
    llm.generate.return_value = "H1: Are there black swans in Australia?\nH2: Photos of earth from space."
    
    # Test Critic
    critic = Critic(lake, llm)
    questions = critic.critique(hypotheses)
    
    print(f"Critic generated {len(questions)} questions:")
    for q in questions:
        print(f"- {q['content']['question']} (Target: {q['content']['target_hypothesis_id']})")
        
    if len(questions) == 2:
        print("Critic verification successful.")
    else:
        print("Critic verification failed: Incorrect number of questions.")

if __name__ == "__main__":
    verify_critic()
