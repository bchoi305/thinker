import json
import datetime
from typing import List, Dict, Any
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Evaluator:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def evaluate(self, lookback_limit: int = 20) -> List[Dict[str, Any]]:
        """
        Compares recent semantic claims against active hypotheses.
        Returns a list of hypothesis updates (new versions of the records).
        """
        # 1. Fetch active hypotheses
        # We need a way to filter by kind="hypothesis". 
        # Since latest_rows returns sorted by time, we might need to scan more to find them.
        # Ideally, we'd have a 'status' filter, but for now we'll fetch recent ones.
        hypotheses_rows = self.lake.latest_rows(kind="hypothesis", limit=10)
        
        with open("loop.log", "a") as f:
            f.write(f"    [Evaluator] Found {len(hypotheses_rows)} raw hypothesis rows.\n")

        if not hypotheses_rows:
            return []

        active_hypotheses = []
        for row in hypotheses_rows:
            content = row.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {}
            
            # Only evaluate untested or open hypotheses
            if content.get("status") in ["untested", "open"]:
                active_hypotheses.append((row, content))

        with open("loop.log", "a") as f:
            f.write(f"    [Evaluator] Found {len(active_hypotheses)} active hypotheses.\n")

        if not active_hypotheses:
            return []

        # 2. Fetch recent semantic claims (new evidence)
        claims_rows = self.lake.latest_rows(kind="semantic", limit=lookback_limit)
        
        with open("loop.log", "a") as f:
            f.write(f"    [Evaluator] Found {len(claims_rows)} semantic claims.\n")
            
        if not claims_rows:
            return []

        # Prepare text for LLM
        hypotheses_text = ""
        for i, (row, h) in enumerate(active_hypotheses):
            hypotheses_text += f"H{i+1}: {h.get('hypothesis')}\n"

        claims_text = ""
        for c in claims_rows:
            content = c.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {"raw": content}
            claim = content.get("claim") or content.get("text", "")
            if claim:
                claims_text += f"- {claim}\n"

        if not claims_text:
            return []

        # 3. Prompt LLM
        prompt = (
            "<|im_start|>system\n"
            "You are a scientific reviewer. Your job is to evaluate if new evidence supports or contradicts existing hypotheses.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Hypotheses:\n{hypotheses_text}\n"
            f"New Evidence:\n{claims_text}\n\n"
            "For each hypothesis, determine if the evidence SUPPORTS, CONTRADICTS, or is NEUTRAL.\n"
            "Format:\n"
            "H1: [SUPPORTED/CONTRADICTED/NEUTRAL] - [Reasoning]\n"
            "H2: ...\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        try:
            response = self.llm.generate(prompt, temp=0.1, max_tokens=512, stop=["<|im_end|>"])
            with open("loop.log", "a") as f:
                f.write(f"    [Evaluator] Analysis:\n{response}\n")
        except Exception as e:
            with open("loop.log", "a") as f:
                f.write(f"    [Evaluator] Failed: {e}\n")
            return []

        # 4. Parse and Update
        updates = []
        lines = response.strip().split("\n")
        for i, (row, h) in enumerate(active_hypotheses):
            marker = f"H{i+1}:"
            for line in lines:
                if line.startswith(marker):
                    # Parse status
                    lower_line = line.lower()
                    new_status = h.get("status")
                    confidence = h.get("confidence", 0.5)
                    
                    if "supported" in lower_line:
                        new_status = "verified" if confidence > 0.8 else "open"
                        confidence = min(1.0, confidence + 0.1)
                    elif "contradicted" in lower_line:
                        new_status = "rejected" if confidence < 0.2 else "open"
                        confidence = max(0.0, confidence - 0.2)
                    
                    # Only update if changed
                    if confidence != h.get("confidence"):
                        # Create new record version
                        new_record = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "kind": "hypothesis",
                            "content": {
                                "hypothesis": h.get("hypothesis"),
                                "status": new_status,
                                "confidence": round(confidence, 2),
                                "origin": "evaluator",
                                "last_evidence": line.split("-", 1)[1].strip() if "-" in line else "Updated by evaluator"
                            },
                            "tags": ["auto-generated", "hypothesis", "evaluation"]
                        }
                        updates.append(new_record)
                    break
        
        return updates
