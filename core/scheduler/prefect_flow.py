from __future__ import annotations

import asyncio
from prefect import flow, task

from core.scheduler.loop import Orchestrator


_orch = Orchestrator()


@task
async def run_iteration():
    await _orch.run_once()


@flow(name="thinker-iteration")
async def thinker_flow():
    await run_iteration()


if __name__ == "__main__":
    asyncio.run(thinker_flow())

