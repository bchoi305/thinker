from __future__ import annotations

import json
import uuid
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from core.config import PATHS
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Director:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm
        self.projects_path = PATHS.data / "projects.json"
        self._load_state()

    def _load_state(self):
        if self.projects_path.exists():
            try:
                self.state = json.loads(self.projects_path.read_text())
            except Exception:
                self.state = {"active_project_id": None, "projects": []}
        else:
            self.state = {"active_project_id": None, "projects": []}

    def _save_state(self):
        self.projects_path.parent.mkdir(parents=True, exist_ok=True)
        self.projects_path.write_text(json.dumps(self.state, indent=2))

    def create_project(self, goal: str) -> str:
        """Creates a new project with the given goal."""
        project_id = str(uuid.uuid4())
        
        # Use LLM to break down goal into milestones
        milestones = self._generate_milestones(goal)
        
        project = {
            "id": project_id,
            "goal": goal,
            "status": "active",
            "created_at": datetime.datetime.now().isoformat(),
            "milestones": milestones,
            "log": []
        }
        
        self.state["projects"].append(project)
        self.state["active_project_id"] = project_id
        self._save_state()
        print(f"    [Director] Created project: {goal} ({len(milestones)} milestones)")
        return project_id

    def _generate_milestones(self, goal: str) -> List[Dict[str, Any]]:
        prompt = (
            "<|im_start|>system\n"
            "You are a research project manager.\n"
            "Break down the following goal into 3-5 sequential research milestones.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Goal: {goal}\n\n"
            "Format:\n"
            "1. [Milestone 1]\n"
            "2. [Milestone 2]\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        try:
            response = self.llm.generate(prompt, temp=0.3, max_tokens=512, stop=["<|im_end|>"])
            milestones = []
            for line in response.strip().split("\n"):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith("-")):
                    desc = line.split(".", 1)[1].strip() if "." in line else line.lstrip("- ")
                    milestones.append({
                        "id": str(uuid.uuid4()),
                        "description": desc,
                        "status": "pending"
                    })
            return milestones
        except Exception as e:
            print(f"    [!] Director failed to generate milestones: {e}")
            return [{"id": str(uuid.uuid4()), "description": "Initial research", "status": "pending"}]

    def plan_next_step(self) -> Optional[Dict[str, Any]]:
        """
        Returns a task/question to focus on for the current loop.
        """
        active_id = self.state.get("active_project_id")
        if not active_id:
            return None
            
        project = next((p for p in self.state["projects"] if p["id"] == active_id), None)
        if not project:
            return None
            
        # Find first pending milestone
        current_milestone = next((m for m in project["milestones"] if m["status"] == "pending"), None)
        
        if not current_milestone:
            print(f"    [Director] Project '{project['goal']}' completed!")
            return None
            
        print(f"    [Director] Focus: {current_milestone['description']}")
        
        # Return as a question-like object
        return {
            "content": {
                "question": f"Research task: {current_milestone['description']}",
                "context": f"Project: {project['goal']}"
            },
            "kind": "task"
        }

    def update_progress(self, memories: List[Dict[str, Any]]):
        """
        Reviews recent memories to see if the current milestone is complete.
        """
        active_id = self.state.get("active_project_id")
        if not active_id:
            return

        project = next((p for p in self.state["projects"] if p["id"] == active_id), None)
        if not project:
            return

        current_milestone = next((m for m in project["milestones"] if m["status"] == "pending"), None)
        if not current_milestone:
            return

        # Simple heuristic: Ask LLM if recent memories satisfy the milestone
        # For now, we'll just log that we are working on it.
        # Implementing full verification is complex, so we'll skip auto-completion for this iteration.
        pass
