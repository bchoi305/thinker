from __future__ import annotations

import json
import datetime
import uuid
from typing import List, Dict, Any
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Critic:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def critique(self, hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Takes a list of hypothesis records.
        Generates falsification queries (search queries aimed at disproving them).
        Returns a list of new 'question' records.
        """
        if not hypotheses:
            return []

        print(f"    [Critic] Critiquing {len(hypotheses)} hypotheses...")
        
        # Prepare context
        hypotheses_text = ""
        valid_hypotheses = []
        
        for i, h in enumerate(hypotheses):
            content = h.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {"hypothesis": content}
            
            hyp_text = content.get("hypothesis") or content.get("claim")
            if hyp_text:
                hypotheses_text += f"H{i+1}: {hyp_text}\n"
                valid_hypotheses.append(h)

        if not valid_hypotheses:
            return []

        # Prompt LLM
        prompt = (
            "<|im_start|>system\n"
            f"Current Date: {datetime.datetime.now().strftime('%Y-%m-%d')}\n"
            "You are a scientific critic. Your goal is to FALSIFY hypotheses.\n"
            "For each hypothesis, generate a search query that would find CONTRADICTORY evidence.\n"
            "Do not ask for confirmation. Ask for disproof.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Hypotheses:\n{hypotheses_text}\n\n"
            "Generate exactly one falsification search query for each hypothesis.\n"
            "Format:\n"
            "H1: [Query]\n"
            "H2: [Query]\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        try:
            response = self.llm.generate(prompt, temp=0.3, max_tokens=512, stop=["<|im_end|>"])
            with open("loop.log", "a") as f:
                f.write(f"    [Critic] Critique:\n{response}\n")
        except Exception as e:
            print(f"    [!] Critic failed: {e}")
            with open("loop.log", "a") as f:
                f.write(f"    [!] Critic failed: {e}\n")
            return []

        # Parse output
        new_questions = []
        lines = response.strip().split("\n")
        for line in lines:
            line = line.strip()
            if ":" in line and line.startswith("H"):
                try:
                    parts = line.split(":", 1)
                    idx_str = parts[0].replace("H", "").strip()
                    query = parts[1].strip()
                    
                    if query and idx_str.isdigit():
                        idx = int(idx_str) - 1
                        if 0 <= idx < len(hypotheses):
                            # Create a question record
                            rec = {
                                "id": str(uuid.uuid4()),
                                "timestamp": datetime.datetime.now().isoformat(),
                                "kind": "question",
                                "content": {
                                    "question": query,
                                    "status": "open",
                                    "origin": "critic",
                                    "intent": "falsification",
                                    "target_hypothesis_id": hypotheses[idx].get("id")
                                },
                                "tags": ["auto-generated", "critic", "falsification"]
                            }
                            new_questions.append(rec)
                except Exception:
                    continue

        if new_questions:
            print(f"    [Critic] Generated {len(new_questions)} falsification queries.")
            
        return new_questions
