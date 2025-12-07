import json
import datetime
from typing import List, Dict, Any
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Reasoner:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def reason(self, lookback_limit: int = 20) -> List[Dict[str, Any]]:
        """
        Reads recent semantic memories (claims), synthesizes them, and generates scientific hypotheses.
        Returns a list of hypothesis records.
        """
        # 1. Fetch recent semantic memories (claims derived from thinking)
        memories = self.lake.latest_rows(kind="semantic", limit=lookback_limit)
        
        if not memories:
            return []

        # 2. Prepare context
        context_text = ""
        total_chars = 0
        max_context_chars = 2000
        
        for m in memories:
            content = m.get("content", {})
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except:
                    content = {"raw": content}
            
            # Semantic memories usually have 'claim' or 'topic'
            claim = content.get("claim") or content.get("text", "")
            # Sanitize
            claim = " ".join(claim.split())
            
            if total_chars + len(claim) > max_context_chars:
                break
            
            context_text += f"- {claim}\n"
            total_chars += len(claim)

        # 2.5 Fetch recent hypotheses to avoid duplication
        recent_hypotheses = self.lake.latest_rows(kind="hypothesis", limit=10)
        existing_hyp_text = ""
        for h in recent_hypotheses:
            content = h.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {}
            h_text = content.get("hypothesis")
            if h_text:
                existing_hyp_text += f"- {h_text}\n"

        # 3. Prompt the LLM
        prompt = (
            "<|im_start|>system\n"
            f"Current Date: {datetime.datetime.now().strftime('%Y-%m-%d')}\n"
            "You are a scientific theorist. Your goal is to formulate testable hypotheses based on observed claims.\n"
            "A good hypothesis follows the form: 'If [X], then [Y], because [Z].'\n"
            "IMPORTANT: Do not repeat the existing hypotheses listed below. Generate NOVEL ones.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Recent Claims:\n{context_text}\n\n"
            f"Existing Hypotheses (DO NOT REPEAT):\n{existing_hyp_text}\n\n"
            "Synthesize these claims and generate 2 novel hypotheses.\n"
            "Format:\n"
            "1. [Hypothesis 1]\n"
            "2. [Hypothesis 2]\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        try:
            response = self.llm.generate(
                prompt, 
                temp=0.4, 
                max_tokens=512,
                stop=["<|im_end|>"]
            )
            
            # Log for debugging
            with open("loop.log", "a") as f:
                f.write(f"    [Reasoner] Generated:\n{response}\n")
                
        except Exception as e:
            with open("loop.log", "a") as f:
                f.write(f"    [Reasoner] Failed: {e}\n")
            # Return empty list on failure to avoid crashing the loop
            return []

        # 4. Parse Output
        hypotheses = []
        for line in response.strip().split("\n"):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith("-")):
                if line[0].isdigit() and ". " in line:
                    h = line.split(". ", 1)[1].strip()
                elif line.startswith("- "):
                    h = line[2:].strip()
                else:
                    continue
                
                if len(h) > 20:
                    hypotheses.append(h)

        import uuid
        # 5. Create Records
        new_records = []
        for h in hypotheses:
            record = {
                "id": str(uuid.uuid4()),
                "timestamp": datetime.datetime.now().isoformat(),
                "kind": "hypothesis",
                "content": {
                    "hypothesis": h,
                    "status": "untested",
                    "confidence": 0.5,
                    "origin": "reasoner"
                },
                "tags": ["auto-generated", "hypothesis"]
            }
            new_records.append(record)

        return new_records
