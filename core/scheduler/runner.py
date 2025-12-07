from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import uuid
from pathlib import Path
from typing import List

from core.scheduler.budget import get_budget
from core.agents.thinker import ThinkerLLM
from core.agents.crawler import crawl_concurrent
from core.agents.reader import make_episodic
from core.config import PATHS
from core.memory.lake import write_record, MemoryLake
from core.memory.pipeline import enrich_and_store
from core.mcp_client import MCPClient
from core.agents.reflector import Reflector
from core.agents.reasoner import Reasoner
from core.agents.evaluator import Evaluator
from core.agents.curiosity import Curiosity
from core.agents.critic import Critic
from core.agents.director import Director
from core.agents.lab import Lab
from core.agents.curator import Curator
from core.memory.graph_index import GraphIndex
import re


def _load_crawl_cfg():
    cfg_path = Path("configs/crawl.toml")
    seed_urls = ["https://example.com/"]
    concurrency = 2
    pages_per_day = 200
    try:
        try:
            import tomllib as toml  # py311+
        except Exception:
            import tomli as toml  # type: ignore
        if cfg_path.exists():
            with cfg_path.open("rb") as f:
                cfg = toml.load(f)
            seed_urls = cfg.get("seed_urls") or seed_urls
            concurrency = int(cfg.get("concurrency") or concurrency)
            pages_per_day = int(cfg.get("pages_per_day") or pages_per_day)
    except Exception:
        pass
    return seed_urls, concurrency, pages_per_day


def thinker_loop_local() -> None:
    budget = get_budget()
    # Initialize LLM if available; otherwise skip think step
    model = None
    try:
        model = ThinkerLLM(
            model_path=os.environ.get("THINKER_MODEL", "models/model.gguf"),
            ctx_len=budget.max_ctx,
            n_gpu_layers=-1,
            threads=8,
            batch=1024,
        )
    except Exception:
        print("    [!] LLM not available. Skipping think step.")
        model = None
    else:
        print("    [+] LLM initialized.")

    # Plan
    seed_urls, concurrency, pages_per_day = _load_crawl_cfg()
    lake = MemoryLake()
    
    # Check for interrupts (with state tracking)
    interrupt_state_path = PATHS.data / "interrupt_state.json"
    last_processed_id = None
    if interrupt_state_path.exists():
        try:
            last_processed_id = json.loads(interrupt_state_path.read_text()).get("last_id")
        except Exception:
            pass

    latest_pref = None
    new_interrupt_detected = False
    try:
        prefs = lake.latest_rows(kind="preference", limit=1)
        if prefs:
            latest_pref = prefs[0]
            # Handle potential string format of record
            if isinstance(latest_pref, str):
                try: latest_pref = json.loads(latest_pref)
                except: latest_pref = {}
            
            if isinstance(latest_pref, dict) and latest_pref.get("id") != last_processed_id:
                new_interrupt_detected = True
                try:
                    interrupt_state_path.parent.mkdir(parents=True, exist_ok=True)
                    interrupt_state_path.write_text(json.dumps({"last_id": latest_pref.get("id")}))
                except Exception as e:
                    print(f"    [!] Failed to save interrupt state: {e}")
    except Exception:
        pass

    # Check for overrides from interrupts (only if new)
    if new_interrupt_detected and latest_pref:
        try:
            p = latest_pref.get("content", {})
            if isinstance(p, str):
                try: p = json.loads(p)
                except: p = {}
            
            if isinstance(p, dict):
                # Check for explicit seed_urls
                if p.get("seed_urls"):
                    seed_urls = p["seed_urls"]
                    print(f"    [!] Interrupt override: Crawling {len(seed_urls)} user-provided URLs.")
                # Check for command/topic (simple heuristic: if command looks like a URL, use it)
                cmd = p.get("command")
                if cmd and (cmd.startswith("http://") or cmd.startswith("https://")):
                    seed_urls = [cmd]
                    print(f"    [!] Interrupt override: Crawling user-provided URL: {cmd}")
        except Exception:
            pass

    # Check for auto-generated research questions (always append if available)
    if True:
        try:
            lake = MemoryLake()
            # Look for open questions
            # Fetch more candidates for prioritization
            questions = lake.latest_rows(kind="question", limit=20)
            
            # Inject synthetic question from interrupt if available
            # This ensures immediate action on the user's command
            if new_interrupt_detected and latest_pref:
                try:
                    p = latest_pref.get("content", {})
                    if isinstance(p, str):
                        try: p = json.loads(p)
                        except: p = {}
                    
                    if isinstance(p, dict):
                        cmd = p.get("command") or p.get("preference") or p.get("note")
                        # Only use if it's NOT a URL (URLs are handled by seed_urls override)
                        if cmd and not (cmd.startswith("http://") or cmd.startswith("https://")):
                            print(f"    [!] Interrupt detected. Injecting question: {cmd}")
                            with open("loop.log", "a") as f:
                                f.write(f"    [!] Interrupt detected. Injecting question: {cmd}\n")
                            
                            # Create synthetic question
                            syn_q = {
                                "id": str(uuid.uuid4()),
                                "kind": "question",
                                "content": {"question": cmd},
                                "source": {"collector": "interrupt"},
                                "timestamp": datetime.now(timezone.utc).isoformat()
                            }
                            questions.insert(0, syn_q)
                except Exception as e:
                    print(f"    [!] Failed to inject interrupt question: {e}")
            
            # Prioritize with Curiosity
            if model is not None and questions:
                try:
                    with open("loop.log", "a") as f:
                        f.write(f"    [>] Prioritizing {len(questions)} questions...\n")
                    curiosity = Curiosity(lake, model)
                    questions = curiosity.prioritize(questions, limit=5)
                    with open("loop.log", "a") as f:
                        f.write("    [+] Priority sorted.\n")
                except Exception as e:
                    with open("loop.log", "a") as f:
                        f.write(f"    [!] Prioritization failed: {e}\n")
                    questions = questions[:5]
            else:
                questions = questions[:5]

            # Director Override
            if model is not None:
                try:
                    director = Director(lake, model)
                    task = director.plan_next_step()
                    if task:
                        # Insert high-priority task from Director
                        questions.insert(0, task)
                        print(f"    [Director] Injected task: {task['content']['question']}")
                        with open("loop.log", "a") as f:
                            f.write(f"    [Director] Injected task: {task['content']['question']}\n")
                except Exception as e:
                    print(f"    [!] Director failed: {e}")

            new_seeds = []
            for q in questions:
                content = q.get("content", {})
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except:
                        content = {}
                
                q_text = content.get("question")
                if q_text:
                    # Convert question to search query (simple heuristic)
                    # In a real system, we'd use an LLM to generate a query.
                    # For now, just use the question text as a 'seed' which the crawler might need to handle
                    # or we assume the crawler can take a query.
                    # Wait, crawler expects URLs.
                    # We need a way to turn a question into a URL.
                    # For now, let's use a placeholder search URL or assume the crawler can handle "search: query"
                    # But crawl_concurrent expects URLs.
                    # Let's construct a Google Scholar or Arxiv search URL.
                    # Use Wikipedia as it is generally crawlable
                    query = q_text.replace(" ", "+")
                    new_seeds.append(f"https://en.wikipedia.org/w/index.php?search={query}&title=Special:Search&fulltext=1")
                    # new_seeds.append(f"https://scholar.google.com/scholar?q={query}")
                    # new_seeds.append(f"https://arxiv.org/search/?query={query}&searchtype=all")
            
            if new_seeds:
                seed_urls = new_seeds[:5]
                print(f"    [+] Plan: Derived {len(seed_urls)} search URLs from research questions.")
                with open("loop.log", "a") as f:
                    f.write(f"    [+] Plan: Derived {len(seed_urls)} search URLs from research questions.\n")
        except Exception as e:
            print(f"    [!] Failed to load research questions: {e}")

    state_path = PATHS.data / "crawler_state.json"
    pages_left = pages_per_day
    today = datetime.now(timezone.utc).date().isoformat()
    try:
        if state_path.exists():
            st = json.loads(state_path.read_text())
            if st.get("date") == today:
                pages_left = max(0, pages_per_day - int(st.get("count", 0)))
    except Exception:
        pass

    to_crawl = seed_urls[: pages_left]
    print(f"    [+] Plan: Crawl {len(to_crawl)} URLs (Pages left today: {pages_left})")

    # Gather
    if to_crawl:
        try:
            print(f"    [>] Crawling {len(to_crawl)} URLs...")
            docs = __import__("asyncio").run(crawl_concurrent(to_crawl, concurrency=concurrency))
            print(f"    [+] Fetched {len(docs)} documents.")
        except Exception as e:
            print(f"    [!] Crawl failed: {e}")
            docs = []
        recs = []
        for d in docs:
            try:
                recs.append(
                    make_episodic({"url": d.get("url"), "text": d.get("text"), "title": None}, "crawler:v1")
                )
            except Exception:
                continue
        # Persist and index each episodic record so chat has context
        for rec in recs:
            try:
                enrich_and_store(rec, write_record)
            except Exception:
                # Fallback to raw write if enrichment/indexing fails
                write_record(PATHS.memory, rec)
        # Update crawl state
        try:
            st = {"date": today, "count": 0}
            if state_path.exists():
                st_loaded = json.loads(state_path.read_text())
                if st_loaded.get("date") == today:
                    st["count"] = int(st_loaded.get("count", 0))
            st["count"] += len(recs)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(st))
        except Exception as e:
            print(f"    [!] Failed to update crawl state: {e}")
            pass

    # Think
    if model is not None:
        # Check for latest preference/interrupt
        goal = "Summarize new items into semantic claims"
        try:
            # Use cached latest_pref to set goal persistently
            if latest_pref:
                p = latest_pref.get("content", {})
                if isinstance(p, str):
                    try: p = json.loads(p)
                    except: p = {}
                
                if isinstance(p, dict):
                    # Handle both full interrupt and simple interrupt formats
                    user_goal = p.get("note") or p.get("preference") or p.get("command")
                    if user_goal:
                        goal = f"User focus: {user_goal}. Summarize relevant facts."
                        # Only log if it's a new interrupt
                        if new_interrupt_detected:
                            print(f"    [!] Interrupt detected. New goal: {goal}")
        except Exception:
            pass

        # Initialize MCP if configured
        mcp = None
        tools = []
        mcp_cmd = os.environ.get("THINKER_MCP_SERVER")
        if mcp_cmd:
            try:
                # Simple parsing: assume command is space-separated string
                parts = mcp_cmd.split()
                mcp = MCPClient(parts[0], parts[1:])
                mcp.start()
                tools = mcp.list_tools()
                print(f"    [+] MCP Connected. Tools: {[t['name'] for t in tools]}")
            except Exception as e:
                print(f"    [!] MCP Connection failed: {e}")

        print(f"    [>] Thinking ({goal})...")
        with open("loop.log", "a") as f:
            f.write(f"    [>] Thinking ({goal})...\n")
        
        # ReAct Loop (max 3 turns)
        max_turns = 3
        # Use ChatML format for Qwen3
        current_prompt = (
            "<|im_start|>system\n"
            "You are Thinker, an autonomous research agent.\n"
            "Your goal is to distill facts and synthesize knowledge from the provided context.\n"
            "You have access to tools. Use them if needed to gather more information.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Current Goal: {goal}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        
        for _ in range(max_turns):
            try:
                text = model.generate(
                    current_prompt,
                    temp=0.3,
                    top_p=0.9,
                    max_tokens=512,
                    tools=tools,
                    stop=["<|im_end|>"]
                )
                
                # Check for tool call
                # Format: [TOOL_CALL: name(arg="val")]
                # Regex to capture name and args
                match = re.search(r"\[TOOL_CALL:\s*(\w+)\((.*)\)\]", text)
                if match and mcp:
                    tool_name = match.group(1)
                    args_str = match.group(2)
                    print(f"    [!] Tool Call: {tool_name}({args_str})")
                    
                    # Parse args (hacky, assumes valid python/json syntax)
                    # For robustness, we should use a proper parser, but for now:
                    try:
                        # Wrap in dict to parse kwargs-style
                        # This is risky but works for simple cases like arg="val"
                        # Better: ask LLM for JSON
                        # For now, let's try to eval it as a dict content? No, unsafe.
                        # Let's assume the LLM outputs JSON-like args if we asked for it.
                        # But our prompt said name(arg="val").
                        # Let's try to parse it manually or use a safer eval.
                        # For this demo, we'll try to construct a dict.
                        # Actually, let's just pass the raw string if the tool expects it?
                        # No, MCP needs a dict.
                        # Let's try to use eval() but ONLY with literals.
                        args = eval(f"dict({args_str})", {"__builtins__": {}})
                    except Exception:
                        args = {"raw": args_str}

                    # Execute tool
                    result = mcp.call_tool(tool_name, args)
                    print(f"    [<] Tool Result: {str(result)[:100]}...")
                    
                    # Append result to prompt and continue
                    current_prompt += f"\n{text}\n[TOOL_RESULT]\n{result}\n"
                    continue # Loop again to let LLM use the result
                
                # If no tool call, we are done
                break
                
            except Exception as e:
                print(f"    [!] Thinking/Tool failed: {e}")
                break
        
        if mcp:
            mcp.stop()
            print("    [+] Thought generated.")
            rec = {
                "id": str(uuid.uuid4()),
                "kind": "semantic",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": {"uri": None, "collector": "thinker"},
                "provenance": {"parents": [], "transform": "distill", "model": "thinker", "params": {}},
                "content": {"topic": "demo", "claim": text, "evidence": [], "contradictions": []},
                "embeddings": None,
                "scores": {"credibility": 0.7, "coherence": 0.8},
                "tags": ["demo"],
            }
            write_record(PATHS.memory, rec)
            write_record(PATHS.memory, rec)
            print("    [+] Memory stored (semantic).")

            # Curate (Knowledge Graph)
            try:
                with open("loop.log", "a") as f:
                    f.write("    [>] Curating knowledge graph...\n")
                curator = Curator()
                graph = GraphIndex()
                # Fetch recent semantic memories to link
                recent_semantic = lake.latest_rows(kind="semantic", limit=50)
                # Convert dicts back to MemoryRecord objects (simplified for now, Curator expects objects)
                # Actually Curator expects MemoryRecord objects.
                # We need to reconstruct them or modify Curator to accept dicts.
                # Let's check Curator.build_relations signature.
                # It expects List[MemoryRecord].
                # But lake.latest_rows returns dicts.
                # We should probably modify Curator to accept dicts or convert them here.
                # Converting is safer for now without changing Curator.
                from core.memory.schema import MemoryRecord
                
                semantic_objs = []
                for r in recent_semantic:
                    try:
                        # Minimal reconstruction
                        rec_obj = MemoryRecord(
                            id=r["id"],
                            kind=r["kind"],
                            timestamp=r["timestamp"],
                            content=r["content"],
                            source=r.get("source") or {},
                            provenance=r.get("provenance") or {},
                            embeddings=r.get("embeddings"),
                            scores=r.get("scores"),
                            tags=r.get("tags") or []
                        )
                        semantic_objs.append(rec_obj)
                    except Exception:
                        pass
                
                if semantic_objs:
                    edges_count = curator.build_relations(semantic_objs, graph)
                    if edges_count > 0:
                        print(f"    [+] Curator created {edges_count} new edges.")
                        with open("loop.log", "a") as f:
                            f.write(f"    [+] Curator created {edges_count} new edges.\n")
            except Exception as e:
                with open("loop.log", "a") as f:
                    f.write(f"    [!] Curation failed: {e}\n")

        # Reflect
        if model is not None:
            try:
                with open("loop.log", "a") as f:
                    f.write("    [>] Reflecting on recent learnings...\n")
                reflector = Reflector(lake, model)
                questions = reflector.reflect()
                for q_rec in questions:
                    write_record(PATHS.memory, q_rec)
                if questions:
                    with open("loop.log", "a") as f:
                        f.write(f"    [+] Saved {len(questions)} new research questions.\n")
                else:
                    with open("loop.log", "a") as f:
                        f.write("    [!] Reflector returned no questions.\n")
            except Exception as e:
                with open("loop.log", "a") as f:
                    f.write(f"    [!] Reflection failed: {e}\n")

        # Evaluate Evidence
        if model is not None:
            try:
                with open("loop.log", "a") as f:
                    f.write("    [>] Evaluating evidence...\n")
                evaluator = Evaluator(lake, model)
                updates = evaluator.evaluate()
                for u in updates:
                    write_record(PATHS.memory, u)
                if updates:
                    with open("loop.log", "a") as f:
                        f.write(f"    [+] Evaluator updated {len(updates)} hypotheses.\n")
            except Exception as e:
                with open("loop.log", "a") as f:
                    f.write(f"    [!] Evaluation failed: {e}\n")

        # Reason
        if model is not None:
            try:
                with open("loop.log", "a") as f:
                    f.write("    [>] Reasoning on recent claims...\n")
                reasoner = Reasoner(lake, model)
                hypotheses = reasoner.reason()
                for h_rec in hypotheses:
                    write_record(PATHS.memory, h_rec)
                if hypotheses:
                    with open("loop.log", "a") as f:
                        f.write(f"    [+] Formulated {len(hypotheses)} new hypotheses.\n")
                    
                    # Critic
                    try:
                        with open("loop.log", "a") as f:
                            f.write("    [>] Critiquing hypotheses...\n")
                        critic = Critic(lake, model)
                        falsification_queries = critic.critique(hypotheses)
                        for q_rec in falsification_queries:
                            write_record(PATHS.memory, q_rec)
                        if falsification_queries:
                            with open("loop.log", "a") as f:
                                f.write(f"    [+] Critic raised {len(falsification_queries)} challenges.\n")
                    except Exception as e:
                        with open("loop.log", "a") as f:
                            f.write(f"    [!] Critique failed: {e}\n")

                    # Lab (Experiments)
                    try:
                        with open("loop.log", "a") as f:
                            f.write("    [>] Running experiments...\n")
                        lab = Lab(lake, model)
                        # Run experiments on new hypotheses
                        results = lab.conduct_experiments(hypotheses)
                        for res in results:
                            write_record(PATHS.memory, res)
                        if results:
                            with open("loop.log", "a") as f:
                                f.write(f"    [+] Lab completed {len(results)} experiments.\n")
                    except Exception as e:
                        with open("loop.log", "a") as f:
                            f.write(f"    [!] Lab failed: {e}\n")

            except Exception as e:
                with open("loop.log", "a") as f:
                    f.write(f"    [!] Reasoning failed: {e}\n")

