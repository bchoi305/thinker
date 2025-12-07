from __future__ import annotations

from typing import Optional, Dict

try:
    from playwright.async_api import async_playwright  # type: ignore
except Exception:
    async_playwright = None  # type: ignore


class PlaywrightCrawler:
    def __init__(self, user_agent: str = "ThinkerBot/0.1 (+https://local)") -> None:
        self.user_agent = user_agent

    async def fetch(self, url: str, timeout_ms: int = 15000) -> Optional[Dict]:
        if async_playwright is None:
            return None
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(user_agent=self.user_agent)
                page = await context.new_page()
                await page.goto(url, timeout=timeout_ms)
                html = await page.content()
                await browser.close()
                return {
                    "url": url,
                    "status": 200,
                    "content_type": "text/html",
                    "text": html,
                    "html": html,
                }
        except Exception:
            return None

