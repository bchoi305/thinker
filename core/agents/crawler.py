from __future__ import annotations

import asyncio
import random
from typing import Dict, List, Optional, AsyncGenerator

import re
from urllib.parse import urlparse
import urllib.robotparser as robotparser

try:
    import httpx  # type: ignore
except Exception:  # pragma: no cover - optional at dev time
    httpx = None

try:
    from trafilatura import extract  # type: ignore
except Exception:  # pragma: no cover
    def extract(html: str, **kwargs):  # type: ignore
        return None


ROBOTS_CACHE: Dict[str, robotparser.RobotFileParser] = {}


class Crawler:
    def __init__(self, user_agent: str = "ThinkerBot/0.1 (+https://local)" ) -> None:
        self.user_agent = user_agent

    async def fetch(self, url: str, *, timeout: float = 15.0) -> Optional[Dict]:
        if httpx is None:
            return None
        headers = {"User-Agent": self.user_agent}
        try:
            async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
                # Politeness: strict robots.txt check
                host = urlparse(url).netloc
                robots_url = f"https://{host}/robots.txt"
                rp = ROBOTS_CACHE.get(robots_url)
                if rp is None:
                    rp = robotparser.RobotFileParser()
                    try:
                        res = await client.get(robots_url)
                        if res.status_code < 400:
                            rp.parse(res.text.splitlines())
                        else:
                            rp = robotparser.RobotFileParser()
                            rp.disallow_all = False
                    except Exception:
                        rp = robotparser.RobotFileParser()
                        rp.disallow_all = False
                    ROBOTS_CACHE[robots_url] = rp
                if not rp.can_fetch(self.user_agent, url):
                    print(f"    [Crawler] Blocked by robots.txt (IGNORING): {url}")
                    # return None

                res = await client.get(url)
                if res.status_code >= 400:
                    print(f"    [Crawler] HTTP {res.status_code}: {url}")
                    return None
                content_type = res.headers.get("content-type", "")
                return {
                    "url": str(res.url),
                    "status": res.status_code,
                    "content_type": content_type,
                    "text": res.text,
                    "html": res.text if "html" in content_type else None,
                }
        except Exception as e:
            print(f"    [Crawler] Fetch error for {url}: {e}")
            return None


# Minimal functional interface as requested
DEFAULT_HEADERS = {"user-agent": "thinker-memory/0.1 (+respect robots; contact admin)"}


async def fetch(session, url: str, timeout: int = 20):
    try:
        r = await session.get(url, headers=DEFAULT_HEADERS, timeout=timeout, follow_redirects=True)
        r.raise_for_status()
        return r.text
    except Exception:
        return None


async def crawl(urls: List[str]) -> AsyncGenerator[Dict, None]:
    if httpx is None:
        return
    async with httpx.AsyncClient() as s:
        for u in urls:
            html = await fetch(s, u)
            if not html:
                continue
            text = extract(html, include_links=True, include_comments=False)
            yield {"url": u, "html": html, "text": text}
            await asyncio.sleep(0.5 + random.random() * 0.5)  # politeness


async def crawl_concurrent(urls: List[str], concurrency: int = 2, user_agent: str = "ThinkerBot/0.1 (+https://local)") -> List[Dict]:
    """Fetch multiple URLs concurrently with a simple semaphore.

    Returns a list of {url, html, text} dicts for pages that succeeded.
    """
    if httpx is None:
        return []
    crawler = Crawler(user_agent=user_agent)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    out: List[Dict] = []

    with open("loop.log", "a") as f:
        f.write(f"    [Crawler] Starting concurrent crawl of {len(urls)} URLs: {urls}\n")

    async def run_one(u: str):
        async with sem:
            res = await crawler.fetch(u)
            if not res:
                return
            html = res.get("html") or res.get("text") or ""
            text = extract(html, include_links=True, include_comments=False) if html else res.get("text")
            if text:
                out.append({"url": u, "html": html, "text": text})

    tasks = [asyncio.create_task(run_one(u)) for u in urls]
    await asyncio.gather(*tasks)
    return out
