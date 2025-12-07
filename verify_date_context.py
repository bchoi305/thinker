import unittest
from unittest.mock import MagicMock
from datetime import datetime
from core.agents.critic import Critic
from core.agents.reasoner import Reasoner
from core.agents.lab import Lab

class TestDateContext(unittest.TestCase):
    def setUp(self):
        self.mock_lake = MagicMock()
        self.mock_llm = MagicMock()
        self.today = datetime.now().strftime('%Y-%m-%d')

    def test_critic_date(self):
        agent = Critic(self.mock_lake, self.mock_llm)
        # Mock hypotheses to trigger prompt generation
        hypotheses = [{"content": {"hypothesis": "test"}}]
        agent.critique(hypotheses)
        
        # Check if generate was called
        self.assertTrue(self.mock_llm.generate.called)
        # Get the arguments passed to generate
        args, _ = self.mock_llm.generate.call_args
        prompt = args[0]
        
        print(f"Critic Prompt Date Check: {self.today} in prompt?")
        self.assertIn(f"Current Date: {self.today}", prompt)

    def test_reasoner_date(self):
        agent = Reasoner(self.mock_lake, self.mock_llm)
        # Mock lake to return some claims
        self.mock_lake.latest_rows.return_value = [{"content": {"claim": "test"}}]
        agent.reason()
        
        self.assertTrue(self.mock_llm.generate.called)
        args, _ = self.mock_llm.generate.call_args
        prompt = args[0]
        
        print(f"Reasoner Prompt Date Check: {self.today} in prompt?")
        self.assertIn(f"Current Date: {self.today}", prompt)

    def test_lab_date(self):
        agent = Lab(self.mock_lake, self.mock_llm)
        agent._generate_script("test hypothesis")
        
        self.assertTrue(self.mock_llm.generate.called)
        args, _ = self.mock_llm.generate.call_args
        prompt = args[0]
        
        print(f"Lab Prompt Date Check: {self.today} in prompt?")
        self.assertIn(f"Current Date: {self.today}", prompt)

if __name__ == '__main__':
    unittest.main()
