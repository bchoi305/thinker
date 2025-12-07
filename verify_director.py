import sys
import os
import json
from unittest.mock import MagicMock
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.getcwd())

from core.agents.director import Director
from core.config import PATHS

def verify_director():
    print("Verifying Director...")
    
    # Clean up old state
    state_path = PATHS.data / "projects.json"
    if state_path.exists():
        state_path.unlink()
    
    # Mock Lake and LLM
    lake = MagicMock()
    llm = MagicMock()
    
    # Mock LLM response for milestones
    llm.generate.return_value = "1. Research topic A\n2. Analyze data B"
    
    # Test Director
    director = Director(lake, llm)
    
    # 1. Create Project
    print("Creating project...")
    pid = director.create_project("Solve X")
    print(f"Project ID: {pid}")
    
    # Verify state file
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"State saved. Active project: {state['active_project_id']}")
        if len(state["projects"]) == 1 and len(state["projects"][0]["milestones"]) == 2:
            print("Project creation verified.")
        else:
            print("Project creation failed: Invalid state.")
    else:
        print("Project creation failed: State file not found.")
        
    # 2. Plan Next Step
    print("Planning next step...")
    task = director.plan_next_step()
    if task and "Research topic A" in task["content"]["question"]:
        print(f"Task selected: {task['content']['question']}")
        print("Director verification successful.")
    else:
        print("Director verification failed: Incorrect task.")

if __name__ == "__main__":
    verify_director()
