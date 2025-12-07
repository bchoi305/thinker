from __future__ import annotations

import json
import uuid
import datetime
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from core.config import PATHS
from core.memory.lake import MemoryLake
from core.agents.llm import ThinkerLLM

class Lab:
    def __init__(self, lake: MemoryLake, llm: ThinkerLLM):
        self.lake = lake
        self.llm = llm
        self.work_dir = PATHS.data / "lab"
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def conduct_experiments(self, hypotheses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Reviews hypotheses and generates/executes Python scripts to verify them if possible.
        Returns a list of 'verification' records.
        """
        if not hypotheses:
            return []

        print(f"    [Lab] Reviewing {len(hypotheses)} hypotheses for verification...")
        
        results = []
        
        for h in hypotheses:
            content = h.get("content", {})
            if isinstance(content, str):
                try: content = json.loads(content)
                except: content = {"hypothesis": content}
            
            hyp_text = content.get("hypothesis") or content.get("claim")
            if not hyp_text:
                continue

            # Ask LLM if this can be verified with code
            # (Simple heuristic or prompt)
            # For now, let's just try to generate a script for every hypothesis, 
            # but instruct the LLM to return "NO_CODE" if it's not applicable.
            
            script = self._generate_script(hyp_text)
            if not script or script.strip() == "NO_CODE":
                continue
                
            print(f"    [Lab] Generating experiment for: {hyp_text[:50]}...")
            
            # Save script
            script_id = str(uuid.uuid4())
            script_path = self.work_dir / f"experiment_{script_id}.py"
            script_path.write_text(script)
            
            # Execute script
            output = self._execute_script(script_path)
            
            # Record result
            rec = {
                "id": str(uuid.uuid4()),
                "timestamp": datetime.datetime.now().isoformat(),
                "kind": "verification",
                "content": {
                    "hypothesis_id": h.get("id"),
                    "hypothesis": hyp_text,
                    "script": script,
                    "output": output,
                    "status": "executed" if "Error" not in output else "failed"
                },
                "tags": ["lab", "experiment", "code-execution"]
            }
            results.append(rec)
            
        if results:
            print(f"    [Lab] Completed {len(results)} experiments.")
            
        return results

    def _generate_script(self, hypothesis: str) -> Optional[str]:
        prompt = (
            "<|im_start|>system\n"
            f"Current Date: {datetime.datetime.now().strftime('%Y-%m-%d')}\n"
            "You are a Python expert in a research lab.\n"
            "Your goal is to write a SHORT, SELF-CONTAINED Python script to verify a hypothesis or analyze data related to it.\n"
            "If the hypothesis cannot be verified with code (e.g., purely philosophical), return 'NO_CODE'.\n"
            "Use only standard libraries or numpy/pandas.\n"
            "Print the result to stdout.\n"
            "IMPORTANT: Return ONLY the code inside a markdown code block.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Hypothesis: {hypothesis}\n\n"
            "Write the Python script:\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        try:
            response = self.llm.generate(prompt, temp=0.2, max_tokens=1024, stop=["<|im_end|>"])
            response = response.strip()
            
            if "NO_CODE" in response:
                return None
                
            # Extract code block if present
            if "```python" in response:
                response = response.split("```python")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            else:
                # Fallback: if no code block, check if it looks like code
                # If it contains "import " or "print(", assume it's raw code
                # Otherwise, it's likely chatty text -> fail
                if "import " not in response and "print(" not in response:
                    return None
                
            return response
        except Exception:
            return None

    def _execute_script(self, script_path: Path) -> str:
        try:
            # Run with timeout and capture output
            # Security: This is running locally. In production, use docker/sandbox.
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=30 # 30 seconds timeout
            )
            
            output = result.stdout
            if result.stderr:
                output += f"\n[STDERR]\n{result.stderr}"
                
            return output.strip()
        except subprocess.TimeoutExpired:
            return "Error: Execution timed out."
        except Exception as e:
            return f"Error: {e}"
