"""
browser_adapter.py
==================
Wraps browser-use/browser-use to give SignalForge agents a managed browser
for scraping live news, earnings PDFs, and NSE/BSE filings.

browser-use requires:  pip install browser-use playwright
                       playwright install chromium

Environment variable: OPENAI_API_KEY *or* XAI_API_KEY (browser-use needs an LLM).

Usage
-----
    from integrations.browser_adapter import BrowserAdapter
    import asyncio

    browser = BrowserAdapter()
    text = asyncio.run(browser.fetch_text("https://www.nseindia.com"))
    print(text[:500])
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

# Make the cloned library importable
_BROWSER_USE_ROOT = Path(__file__).parent.parent.parent / "libs" / "browser-use"
if str(_BROWSER_USE_ROOT) not in sys.path:
    sys.path.insert(0, str(_BROWSER_USE_ROOT))


class BrowserAdapter:
    """
    Async browser session for scraping financial content.
    Wraps browser-use's Agent with a simple task-based API.
    """

    def __init__(self, llm: Any = None) -> None:
        """
        Parameters
        ----------
        llm : optional LangChain-compatible LLM object.
              If None, the adapter tries to build one from available env keys.
        """
        self._llm = llm

    def _build_llm(self) -> Any:
        """Create a minimal LLM for browser-use task execution."""
        import os

        if os.environ.get("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI  # type: ignore[import]
                return ChatOpenAI(model="gpt-4o-mini", temperature=0)
            except ImportError:
                pass

        if os.environ.get("XAI_API_KEY"):
            # Grok via OpenAI-compatible endpoint
            try:
                from langchain_openai import ChatOpenAI  # type: ignore[import]
                return ChatOpenAI(
                    model="grok-3-mini",
                    base_url="https://api.x.ai/v1",
                    api_key=os.environ["XAI_API_KEY"],
                    temperature=0,
                )
            except ImportError:
                pass

        raise RuntimeError(
            "browser_adapter requires either OPENAI_API_KEY or XAI_API_KEY "
            "and langchain_openai installed."
        )

    async def run_task(self, task: str) -> str:
        """
        Run a natural-language browser task and return extracted text.

        Parameters
        ----------
        task : str
            Example: "Go to moneycontrol.com and extract today's top market movers table"
        """
        try:
            from browser_use import Agent  # type: ignore[import]
        except ImportError as exc:
            return (
                f"[BrowserAdapter] browser-use not installed. "
                f"Run: pip install browser-use playwright && playwright install chromium. "
                f"Error: {exc}"
            )

        llm = self._llm or self._build_llm()
        agent = Agent(task=task, llm=llm)
        result = await agent.run()
        # browser-use returns an AgentHistoryList; extract the last text result
        if hasattr(result, "final_result"):
            return str(result.final_result() or "")
        return str(result)

    def fetch_text(self, url: str, instruction: str = "Extract all visible text") -> str:
        """
        Synchronous convenience wrapper around run_task.
        """
        task = f"{instruction} from {url}"
        return asyncio.run(self.run_task(task))

    # ------------------------------------------------------------------
    # SignalForge-specific helpers
    # ------------------------------------------------------------------
    async def fetch_nse_announcements(self) -> str:
        """Scrape NSE corporate announcements page."""
        return await self.run_task(
            "Go to https://www.nseindia.com/companies-listing/corporate-filings-announcements "
            "and extract the latest 10 corporate announcement headlines and companies."
        )

    async def fetch_moneycontrol_movers(self) -> str:
        """Scrape today's top gainers and losers from Moneycontrol."""
        return await self.run_task(
            "Go to https://www.moneycontrol.com/stocks/marketstats/nsegainer/index.php "
            "and extract the top-10 gainers table with symbol and % change."
        )
