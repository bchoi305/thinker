from __future__ import annotations

import json
import uuid
import datetime
from typing import List, Dict, Any
from core.config import PATHS
from core.memory.lake import MemoryLake, write_record
from core.agents.llm import ThinkerLLM

class Synthesizer:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def consolidate(self, lookback_limit: int = 50) -> List[Dict[str, Any]]:
        """
        Scans recent semantic memories and synthesizes them into higher-level insights.
        Returns a list of 'insight' records.
        """
        print("    [Synthesizer] Scanning for memories to consolidate...")
        
        # Fetch recent semantic memories
        memories = self.lake.latest_rows(kind="semantic", limit=lookback_limit)
        if not memories:
            print("    [Synthesizer] No memories found.")
            return []
            
        # Simple clustering by just taking them all (for now)
        # In a real system, we'd use embeddings to cluster.
        
        context_text = ""
        for m in memories:
            content = m.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {"raw": content}
            
            claim = content.get("claim") or content.get("text")
            if claim:
                context_text += f"- {claim}\n"
                
        if not context_text:
            return []
            
        print(f"    [Synthesizer] Synthesizing {len(memories)} memories...")
        
        # Prompt LLM
        prompt = (
            "<|im_start|>system\n"
            "You are a research synthesizer. Your goal is to consolidate fragmented facts into higher-level insights.\n"
            "Look for patterns, connections, or contradictions in the provided facts.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Facts:\n{context_text}\n\n"
            "Generate 3 key insights based on these facts.\n"
            "Format:\n"
            "1. [Insight]\n"
            "2. [Insight]\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        try:
            response = self.llm.generate(prompt, temp=0.4, max_tokens=512, stop=["<|im_end|>"])
            
            insights = []
            for line in response.strip().split("\n"):
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith("-")):
                    text = line.split(".", 1)[1].strip() if "." in line else line.lstrip("- ")
                    
                    rec = {
                        "id": str(uuid.uuid4()),
                        "timestamp": datetime.datetime.now().isoformat(),
                        "kind": "insight",
                        "content": {
                            "insight": text,
                            "source_count": len(memories),
                            "origin": "synthesizer"
                        },
                        "tags": ["auto-generated", "insight", "consolidation"]
                    }
                    insights.append(rec)
                    
            if insights:
                print(f"    [Synthesizer] Generated {len(insights)} insights.")
                # Store them
                for rec in insights:
                    write_record(PATHS.memory, rec)
                    
            return insights
            
        except Exception as e:
            print(f"    [!] Synthesis failed: {e}")
            return []
