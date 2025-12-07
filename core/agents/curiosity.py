import json
from typing import List, Dict, Any
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Curiosity:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def prioritize(self, questions: List[Dict[str, Any]], limit: int = 5) -> List[Dict[str, Any]]:
        """
        Scores and prioritizes a list of research questions based on novelty and potential value.
        Returns the top 'limit' questions.
        """
        if not questions:
            return []

        # 1. Prepare context (recent semantic memories to check redundancy)
        recent_memories = self.lake.latest_rows(kind="semantic", limit=20)
        context_text = ""
        total_chars = 0
        max_chars = 2000
        
        for m in recent_memories:
            content = m.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {"raw": content}
            summary = content.get("claim") or content.get("text", "")[:100]
            # Sanitize
            summary = " ".join(summary.split())
            
            if total_chars + len(summary) > max_chars:
                break
                
            context_text += f"- {summary}\n"
            total_chars += len(summary)

        # 2. Prepare questions list
        questions_text = ""
        for i, q in enumerate(questions):
            content = q.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {}
            q_text = content.get("question", "")
            questions_text += f"{i+1}. {q_text}\n"

        if not questions_text:
            return []

        # 3. Prompt LLM to score novelty
        # Log input for debugging
        with open("loop.log", "a") as f:
            f.write(f"    [Curiosity] Context length: {len(context_text)} chars\n")
            f.write(f"    [Curiosity] Questions length: {len(questions_text)} chars\n")

        prompt = (
            "<|im_start|>system\n"
            "You are a research strategist. Rank the candidate questions by NOVELTY (new info) and VALUE (importance).\n"
            "Output ONLY the ranked list.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            "Example Input:\n"
            "1. What is X?\n"
            "2. What is Y?\n"
            "\n"
            "Example Output:\n"
            "1. 2 - Y is more novel.\n"
            "2. 1 - X is known.\n"
            "\n"
            f"Existing Knowledge:\n{context_text}\n\n"
            f"Candidate Questions:\n{questions_text}\n\n"
            "Rank the top 5 questions.\n"
            "Format:\n"
            "1. [Index] - [Reason]\n"
            "2. [Index] - [Reason]\n"
            "...\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

        try:
            response = self.llm.generate(prompt, temp=0.2, max_tokens=256, stop=["<|im_end|>"])
            
            with open("loop.log", "a") as f:
                f.write(f"    [Curiosity] Analysis:\n{response}\n")
                
            # 4. Parse Ranking
            ranked_indices = []
            for line in response.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                    
                # Robust parsing for "1. 3 - Reason" or "1. 3" or "3"
                try:
                    # Remove leading numbering "1. "
                    if ". " in line:
                        parts = line.split(". ", 1)
                        if parts[0].isdigit():
                            line = parts[1]
                    
                    # Extract target index
                    # Handle "3 - Reason"
                    if " - " in line:
                        idx_str = line.split(" - ")[0]
                    else:
                        idx_str = line.split()[0] # Fallback to first word
                        
                    if idx_str.isdigit():
                        idx = int(idx_str)
                        # Handle 0-based vs 1-based confusion from LLM
                        # We asked for index from list which was 1-based in prompt
                        # "1. [Index]" -> if LLM says "1", it means first question
                        idx = idx - 1 
                        
                        if 0 <= idx < len(questions):
                            ranked_indices.append(idx)
                except Exception:
                    continue
            
            # Return sorted questions
            prioritized = [questions[i] for i in ranked_indices]
            
            # Append unranked questions at the end (if any missing)
            seen = set(ranked_indices)
            for i in range(len(questions)):
                if i not in seen:
                    prioritized.append(questions[i])
            
            return prioritized[:limit]

        except Exception as e:
            with open("loop.log", "a") as f:
                f.write(f"    [Curiosity] Failed: {e}\n")
            return questions[:limit] # Fallback to original order
