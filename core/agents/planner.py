from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

from core.memory.schema import MemoryRecord


TaskType = Literal["gather", "think", "curate"]


@dataclass
class Task:
    kind: TaskType
    priority: float
    params: Dict


class Planner:
    """Simple priority planner using preference/meta memories."""

    def __init__(self) -> None:
        pass

    def plan(self, preferences: List[MemoryRecord], metas: List[MemoryRecord], *, budget_tokens: int) -> List[Task]:
        focus_topics: List[str] = []
        for p in preferences:
            topics = p.content.get("topics") or []
            if isinstance(topics, list):
                focus_topics.extend([str(t) for t in topics])

        tasks: List[Task] = []
        gather_tokens = max(2048, int(budget_tokens * 0.3))
        think_tokens = max(2048, int(budget_tokens * 0.5))
        curate_tokens = max(1024, budget_tokens - gather_tokens - think_tokens)

        tasks.append(Task(kind="gather", priority=0.9, params={"topics": focus_topics, "token_budget": gather_tokens}))
        tasks.append(Task(kind="think", priority=0.8, params={"topics": focus_topics, "token_budget": think_tokens}))
        tasks.append(Task(kind="curate", priority=0.6, params={"token_budget": curate_tokens}))
        return tasks
