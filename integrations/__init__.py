"""
SignalForge External Library Integrations
=========================================
Orchestrates nine external repos cloned under e:/quant/libs/ with the
SignalForge trading-system.

Libraries
---------
1.  xai-sdk-python   – xAI Grok LLM API
2.  browser-use      – browser automation for news/web scraping
3.  gmgn-skills      – on-chain Solana/multi-chain MEME token analytics & trading
4.  solana-rugchecker– TS/Node rug-pull risk checker (called via subprocess)
5.  sol-trade-sdk    – Rust Solana DEX trading SDK (called via subprocess/RPC)
6.  solana-defi      – Shyft Solana DeFi data examples
7.  tradingmcp       – MCP server: price data, backtests, smart-money, news
8.  Riskfolio-Lib    – portfolio optimisation (CVaR, HRP, mean-variance)
9.  rotki            – crypto portfolio tracking / tax (Python backend)

LLM providers (auto-detected from env vars, in priority order)
--------------------------------------------------------------
  XAI_API_KEY        → xAI Grok   (grok-3-mini)
  GEMINI_API_KEY     → Google Gemini  (gemini-2.0-flash)
  ANTHROPIC_API_KEY  → Anthropic Claude  (claude-3-5-haiku-20241022)
  OPENAI_API_KEY     → OpenAI ChatGPT   (gpt-4o-mini)
  LLM_PROVIDER       → force a specific provider (xai|gemini|claude|openai)
"""

from .llm_adapter import LLMAdapter
from .xai_adapter import XAIAdapter
from .browser_adapter import BrowserAdapter
from .gmgn_adapter import GMGNAdapter
from .tradingmcp_adapter import TradingMCPAdapter
from .riskfolio_adapter import RiskfolioAdapter
from .solana_adapter import SolanaAdapter
from .rotki_adapter import RotkiAdapter

__all__ = [
    "LLMAdapter",
    "XAIAdapter",
    "BrowserAdapter",
    "GMGNAdapter",
    "TradingMCPAdapter",
    "RiskfolioAdapter",
    "SolanaAdapter",
    "RotkiAdapter",
]
