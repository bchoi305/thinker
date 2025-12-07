import unittest
from unittest.mock import MagicMock
from core.agents.lab import Lab

class TestLabFix(unittest.TestCase):
    def test_extract_code_block(self):
        # Mock LLM
        mock_llm = MagicMock()
        mock_lake = MagicMock()
        lab = Lab(mock_lake, mock_llm)
        
        # Case 1: Chatty response with code block
        mock_llm.generate.return_value = """
        Here is the script:
        ```python
        import pandas as pd
        print("Hello")
        ```
        Hope this helps!
        """
        script = lab._generate_script("Test hypothesis")
        self.assertEqual(script, 'import pandas as pd\n        print("Hello")')
        
        # Case 2: No code block, but valid code
        mock_llm.generate.return_value = """
        import numpy as np
        print("Test")
        """
        script = lab._generate_script("Test hypothesis")
        self.assertEqual(script, 'import numpy as np\n        print("Test")')
        
        # Case 3: Chatty garbage (should return None)
        mock_llm.generate.return_value = """
        I cannot write code for this.
        """
        script = lab._generate_script("Test hypothesis")
        self.assertIsNone(script)

if __name__ == '__main__':
    unittest.main()
