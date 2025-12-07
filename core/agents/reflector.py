import json
import datetime
from typing import List, Dict, Any
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Reflector:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm

    def reflect(self, lookback_limit: int = 20) -> List[Dict[str, Any]]:
        """
        Reads recent episodic memories, reflects on them, and generates research questions.
        Returns a list of generated question records.
        """
        print("    [Reflector] Scanning recent memories...")
        
        # 1. Fetch recent episodic memories
        # We want 'episodic' (crawled content) to reflect on.
        memories = self.lake.latest_rows(kind="episodic", limit=lookback_limit)
        
        if not memories:
            with open("loop.log", "a") as f:
                f.write("    [Reflector] No new memories to reflect on.\n")
            return []

        # 2. Prepare context for LLM - LIMIT LENGTH
        context_text = ""
        total_chars = 0
        max_context_chars = 2000  # Limit to prevent overwhelming the model
        
        for m in memories:
            content = m.get("content", {})
            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except:
                    content = {"raw": content}
            
            summary = content.get("summary") or content.get("title") or content.get("text", "")[:200]
            # Sanitize: remove newlines, extra spaces
            summary = " ".join(summary.split())
            
            if total_chars + len(summary) > max_context_chars:
                break
            
            context_text += f"- {summary}\n"
            total_chars += len(summary)
        
        with open("loop.log", "a") as f:
            f.write(f"    [Reflector] Context length: {total_chars} chars from {len(memories)} memories\n")
            f.write(f"    [Reflector] Sample context: {context_text[:300]}...\n")

        # 3. Prompt the LLM with a simpler format
        prompt = (
            "<|im_start|>system\n"
            f"Current Date: {datetime.datetime.now().strftime('%Y-%m-%d')}\n"
            "You are an autonomous research engine. Your goal is to generate research questions based on the provided text.\n"
            "Output ONLY the questions, numbered 1 to 3.\n"
            "Example:\n"
            "1. What are the long-term effects of X?\n"
            "2. How does Y interact with Z?\n"
            "3. Is there a correlation between A and B?\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Context:\n{context_text}\n\n"
            "Generate 3 research questions based on this context.\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "1."
        )

        try:
            response = self.llm.generate(
                prompt, 
                temp=0.3,  # Lower temperature for more focused output
                max_tokens=512,  # Reduced from 1024
                stop=["<|im_end|>"]  # Remove double newline stop - let it finish
            )
            # Prepend "1." because we forced it in the prompt but the model generates the rest
            response = "1." + response
            with open("loop.log", "a") as f:
                f.write(f"    [Reflector] Full response:\n{response}\n")
                f.write(f"    [Reflector] Response length: {len(response)} chars\n")
        except Exception as e:
            with open("loop.log", "a") as f:
                f.write(f"    [Reflector] LLM generation failed: {e}\n")
            return []

        # 4. Parse Output - look for numbered questions
        questions = []
        try:
            # Split by lines and look for numbered items
            for line in response.strip().split("\n"):
                line = line.strip()
                # Match patterns like "1. Question" or "- Question"
                if line and (line[0].isdigit() or line.startswith("-")):
                    # Remove numbering/bullets
                    if line[0].isdigit() and ". " in line:
                        q = line.split(". ", 1)[1].strip()
                    elif line.startswith("- "):
                        q = line[2:].strip()
                    else:
                        continue
                    
                    if q and len(q) > 10:  # Sanity check
                        questions.append(q)
                        
            with open("loop.log", "a") as f:
                f.write(f"    [Reflector] Parsed {len(questions)} questions\n")
        except Exception as e:
            with open("loop.log", "a") as f:
                f.write(f"    [Reflector] Parsing failed: {e}\n")

        # 5. Save Questions as new memories
        new_records = []
        import uuid
        if questions:
            print(f"    [Reflector] Generated {len(questions)} questions.")
            for q in questions:
                record = {
                    "id": str(uuid.uuid4()),
                    "timestamp": datetime.datetime.now().isoformat(),
                    "kind": "question",
                    "content": {
                        "question": q,
                        "status": "open",
                        "origin": "reflector"
                    },
                    "tags": ["auto-generated", "research-question"]
                }
                # Persist
                # We use the lake's raw write or enrich mechanism. 
                # Since 'question' is a new kind, let's just write it raw for now to avoid embedding overhead if not needed,
                # BUT embedding questions is good for semantic search later.
                # Let's use enrich_and_store if available, or just write_record.
                # We'll assume the runner handles the import of write_record/enrich.
                # For now, return the records so the runner can save them.
                new_records.append(record)
        else:
            print("    [Reflector] No questions generated.")

        return new_records
