import unittest
from unittest.mock import MagicMock
import json
import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.getcwd())

from core.agents.curiosity import Curiosity
from core.agents.reasoner import Reasoner

class TestAgents(unittest.TestCase):
    def setUp(self):
        self.lake = MagicMock()
        self.llm = MagicMock()

    def test_curiosity_prioritize(self):
        print("\nTesting Curiosity...")
        # Setup
        self.lake.latest_rows.return_value = []
        self.llm.generate.return_value = "1. 0 - Novelty\n2. 1 - Importance"
        
        agent = Curiosity(self.lake, self.llm)
        questions = [
            {"content": {"question": "Q1"}},
            {"content": {"question": "Q2"}}
        ]
        
        # Execute
        result = agent.prioritize(questions, limit=2)
        
        # Verify
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["content"]["question"], "Q1")
        print("Curiosity test passed.")

    def test_reasoner_reason(self):
        print("\nTesting Reasoner...")
        # Setup
        self.lake.latest_rows.return_value = [
            {"content": {"claim": "Claim 1"}},
            {"content": {"claim": "Claim 2"}}
        ]
        self.llm.generate.return_value = "1. If Claim 1, then Hypothesis 1.\n2. If Claim 2, then Hypothesis 2."
        
        agent = Reasoner(self.lake, self.llm)
        
        # Execute
        result = agent.reason()
        
        # Verify
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["kind"], "hypothesis")
        self.assertTrue("Hypothesis 1" in result[0]["content"]["hypothesis"])
        print("Reasoner test passed.")

if __name__ == "__main__":
    unittest.main()
