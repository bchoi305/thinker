import sys
import os
import json
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.thinker import Thinker

def verify_thinker():
    print("Verifying Thinker...")
    
    # Mock LLM
    # Thinker uses an internal ThinkerLLM wrapper, but we can mock the inner one or the generate method if we mock the class.
    # However, Thinker instantiates ThinkerLLM inside __init__. 
    # We need to mock core.agents.thinker._InnerThinkerLLM or just mock the instance after creation if possible, 
    # but __init__ might fail if model path is invalid.
    # Let's mock the module imports or use a patch.
    
    # Simpler approach: Mock the LLM class in the module before importing Thinker fully or patch it.
    # But we already imported Thinker.
    
    # Let's try to instantiate Thinker with a dummy path and then replace self.llm
    
    try:
        # We'll rely on the fact that Thinker catches exceptions during LLM init and sets self.llm = None
        # Then we can manually inject a mock LLM.
        thinker = Thinker(model_path="dummy_path")
        
        # Inject Mock LLM
        mock_llm = MagicMock()
        mock_llm.generate.return_value = '{"topic": "AI Safety", "claim": "AI systems must be robust.", "evidence": [], "contradictions": []}'
        thinker.llm = mock_llm
        
        # Test generate_semantic
        print("Testing generate_semantic...")
        topic = "AI Safety"
        notes = "AI systems need to be robust against adversarial attacks."
        
        rec = thinker.generate_semantic(topic, notes)
        
        print(f"Generated Record Kind: {rec.kind}")
        print(f"Content: {rec.content}")
        
        if rec.kind == "semantic" and rec.content.get("topic") == "AI Safety":
            print("Thinker verification successful.")
        else:
            print("Thinker verification failed: Invalid record.")
            
    except Exception as e:
        print(f"Thinker verification failed with error: {e}")

if __name__ == "__main__":
    verify_thinker()
