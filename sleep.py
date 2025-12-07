import os
import sys
from core.config import PATHS
from core.memory.lake import MemoryLake
from core.agents.synthesizer import Synthesizer
from core.agents.thinker import ThinkerLLM

# Add project root to path
sys.path.insert(0, os.getcwd())

def sleep_cycle():
    print("=== Initiating Sleep Cycle ===")
    
    # Initialize
    try:
        lake = MemoryLake()
        model = ThinkerLLM(
            model_path=os.environ.get("THINKER_MODEL", "models/model.gguf"),
            ctx_len=4096,
            n_gpu_layers=-1
        )
    except Exception as e:
        print(f"Failed to initialize: {e}")
        return

    # Synthesize
    synthesizer = Synthesizer(lake, model)
    insights = synthesizer.consolidate()
    
    print("\n=== Sleep Cycle Complete ===")
    print(f"Generated {len(insights)} new insights.")
    for i in insights:
        print(f"- {i['content']['insight']}")

if __name__ == "__main__":
    sleep_cycle()
