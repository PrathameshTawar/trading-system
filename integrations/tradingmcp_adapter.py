"""
tradingmcp_adapter.py
=====================
Integrates atilaahmettaner/tradingmcp into SignalForge.

TradingMCP is an MCP server that exposes:
  • yahoo_price / market_snapshot
  • bitcoin_market_pulse
  • stock_extended_hours
  • stock_options_chain / stock_options_unusual_activity
  • smart_money_analysis / egx_smart_money_scanner
  • backtest_strategy / compare_strategies / walk_forward_backtest_strategy
  • market_sentiment / financial_news

This adapter can run TradingMCP in two ways:
1. In-process (preferred): import the service modules directly.
2. Subprocess MCP: spawn `python -m tradingmcp` and call over stdio JSON-RPC.

Environment variable: MARKETAUX_TOKEN  (for news/sentiment tools)

Usage
-----
    from integrations.tradingmcp_adapter import TradingMCPAdapter
    mcp = TradingMCPAdapter()
    print(mcp.get_price("AAPL"))
    print(mcp.get_market_snapshot(["^NSEI", "BTC-USD", "EURUSD=X"]))
    print(mcp.run_backtest("RELIANCE.NS", "RSI", "1y"))
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TRADINGMCP_SRC = Path(__file__).parent.parent.parent / "libs" / "tradingmcp" / "src"
if str(_TRADINGMCP_SRC) not in sys.path:
    sys.path.insert(0, str(_TRADINGMCP_SRC))


def _safe_import(module: str, package: str = "") -> Any:
    """Import a module, returning None if unavailable."""
    try:
        import importlib
        return importlib.import_module(module)
    except Exception:  # noqa: BLE001
        return None


class TradingMCPAdapter:
    """
    In-process adapter around TradingMCP service modules.
    Falls back to informative error strings on ImportError so the rest
    of SignalForge continues to run even without TradingMCP dependencies.

    Install TradingMCP deps:
        pip install -e e:/quant/libs/tradingmcp
    """

    def __init__(self) -> None:
        self._yf_svc = _safe_import("tradingmcp.core.services.yahoo_finance_service")
        self._bt_svc = _safe_import("tradingmcp.core.services.backtest_service")
        self._sm_svc = _safe_import("tradingmcp.core.services.smart_money_service")
        self._news_svc = _safe_import("tradingmcp.core.services.marketaux_service")
        self._btc_svc = _safe_import("tradingmcp.core.services.bitcoin_market_service")
        self._opts_svc = _safe_import("tradingmcp.core.services.options_service")

    def _unavailable(self, name: str) -> str:
        return (
            f"[TradingMCPAdapter] '{name}' service unavailable. "
            "Install: pip install -e e:/quant/libs/tradingmcp"
        )

    # ------------------------------------------------------------------
    # Price & market data
    # ------------------------------------------------------------------
    def get_price(self, symbol: str) -> dict:
        """Fetch latest quote for any Yahoo Finance symbol."""
        if not self._yf_svc:
            return {"error": self._unavailable("yahoo_finance_service")}
        try:
            return self._yf_svc.get_price(symbol)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_market_snapshot(self, symbols: list[str] | None = None) -> dict:
        """
        Global market snapshot.
        Default symbols include NSE index, BTC, EUR/USD, Gold, Oil.
        """
        if not self._yf_svc:
            return {"error": self._unavailable("yahoo_finance_service")}
        defaults = ["^NSEI", "^NSEBANK", "BTC-USD", "ETH-USD", "GC=F", "CL=F", "EURUSD=X"]
        try:
            return self._yf_svc.get_market_snapshot(symbols or defaults)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_bitcoin_pulse(self) -> dict:
        """Bitcoin market pulse: price, dominance, fear/greed."""
        if not self._btc_svc:
            return {"error": self._unavailable("bitcoin_market_service")}
        try:
            return self._btc_svc.get_bitcoin_market_pulse()
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_extended_hours(self, symbol: str) -> dict:
        """Pre/post-market price for US-listed stocks."""
        svc = _safe_import("tradingmcp.core.services.extended_hours_service")
        if not svc:
            return {"error": self._unavailable("extended_hours_service")}
        try:
            return svc.get_extended_hours_price(symbol)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Options
    # ------------------------------------------------------------------
    def get_options_chain(self, symbol: str, expiry: str | None = None) -> dict:
        """Full options chain for a US stock."""
        if not self._opts_svc:
            return {"error": self._unavailable("options_service")}
        try:
            return self._opts_svc.get_options_chain(symbol, expiry)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_unusual_options(self, symbol: str) -> dict:
        """Unusual options activity scanner."""
        if not self._opts_svc:
            return {"error": self._unavailable("options_service")}
        try:
            return self._opts_svc.get_unusual_options_activity(symbol)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Smart money
    # ------------------------------------------------------------------
    def smart_money_analysis(self, symbol: str, exchange: str = "NSE") -> dict:
        """Smart-money / institutional accumulation signal."""
        if not self._sm_svc:
            return {"error": self._unavailable("smart_money_service")}
        try:
            return self._sm_svc.analyze_smart_money(symbol, exchange)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # Backtesting
    # ------------------------------------------------------------------
    def run_backtest(self, symbol: str, strategy: str = "RSI", period: str = "1y") -> dict:
        """
        Run a strategy backtest via TradingMCP.

        Parameters
        ----------
        symbol   : Yahoo Finance symbol, e.g. "RELIANCE.NS" or "BTC-USD"
        strategy : "RSI" | "MACD" | "BollingerBands" | "SMA_Crossover"
        period   : "3mo" | "6mo" | "1y" | "2y" | "5y"
        """
        if not self._bt_svc:
            return {"error": self._unavailable("backtest_service")}
        try:
            return self._bt_svc.run_backtest(symbol, strategy, period)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def compare_strategies(self, symbol: str, strategies: list[str], period: str = "1y") -> dict:
        """Compare multiple strategies on the same symbol."""
        if not self._bt_svc:
            return {"error": self._unavailable("backtest_service")}
        try:
            return self._bt_svc.compare_strategies(symbol, strategies, period)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def walk_forward_backtest(self, symbol: str, strategy: str = "RSI", period: str = "2y") -> dict:
        """Walk-forward backtest to estimate out-of-sample robustness."""
        if not self._bt_svc:
            return {"error": self._unavailable("backtest_service")}
        try:
            return self._bt_svc.walk_forward_backtest(symbol, strategy, period)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # News & sentiment
    # ------------------------------------------------------------------
    def get_news(self, query: str, limit: int = 5) -> dict:
        """Fetch financial news via Marketaux (requires MARKETAUX_TOKEN)."""
        if not self._news_svc:
            return {"error": self._unavailable("marketaux_service")}
        try:
            return self._news_svc.fetch_news_summary(query, limit)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_sentiment(self, query: str) -> dict:
        """Aggregate sentiment score for a query string or symbol."""
        if not self._news_svc:
            return {"error": self._unavailable("marketaux_service")}
        try:
            return self._news_svc.analyze_sentiment(query)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}
