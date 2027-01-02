"""
gmgn_adapter.py
===============
Integrates GMGNAI/gmgn-skills into SignalForge for real-time on-chain
analytics on Solana, BSC, Base, and ETH meme tokens.

GMGN skills are TypeScript/Node.js; this adapter calls them via the GMGN
REST API (which the skills wrap), or by spawning the Node.js skill runner.

Environment variable: GMGN_API_KEY  (optional – public endpoints work without)

Usage
-----
    from integrations.gmgn_adapter import GMGNAdapter
    gmgn = GMGNAdapter()
    trending = gmgn.get_trending_tokens(chain="sol", timeframe="1h")
    print(trending)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

_GMGN_ROOT = Path(__file__).parent.parent.parent / "libs" / "gmgn-skills"


class GMGNAdapter:
    """
    Calls GMGN on-chain analytics skills.

    Two transport modes
    -------------------
    1. HTTP  – calls the GMGN public REST API directly (no Node required).
    2. Node  – executes the Node.js skill runner in gmgn-skills/src/index.js
               for advanced skill flows.
    """

    BASE_URL = "https://gmgn.ai/defi/quotation/v1"
    CHAINS = ("sol", "bsc", "base", "eth")

    def __init__(self, api_key: str | None = None, mode: str = "http") -> None:
        self.api_key = api_key or os.environ.get("GMGN_API_KEY", "")
        self.mode = mode  # "http" or "node"

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------
    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        try:
            import urllib.request
            import urllib.parse

            url = f"{self.BASE_URL}{path}"
            if params:
                url = f"{url}?{urllib.parse.urlencode(params)}"

            headers = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "url": path}

    # ------------------------------------------------------------------
    # On-chain analytics
    # ------------------------------------------------------------------
    def get_trending_tokens(self, chain: str = "sol", timeframe: str = "1h", limit: int = 20) -> list[dict]:
        """
        Return trending tokens on the given chain in the specified timeframe.

        Parameters
        ----------
        chain     : "sol" | "bsc" | "base" | "eth"
        timeframe : "1m" | "5m" | "1h" | "6h" | "24h"
        limit     : number of tokens to return (max 50)
        """
        data = self._get(
            f"/tokens/trending/{chain}",
            params={"timeframe": timeframe, "limit": limit},
        )
        return data.get("data", data.get("tokens", []))

    def get_token_info(self, chain: str, contract_address: str) -> dict:
        """Fetch fundamentals for a specific token contract."""
        return self._get(f"/tokens/{chain}/{contract_address}")

    def get_wallet_holdings(self, chain: str, wallet_address: str) -> dict:
        """Get current holdings and recent P&L for a wallet."""
        return self._get(f"/wallet/{chain}/{wallet_address}/holdings")

    def get_smart_money_positions(self, chain: str = "sol", limit: int = 10) -> list[dict]:
        """Return tokens with heavy smart-money / KOL accumulation."""
        data = self._get(
            f"/tokens/smart_money/{chain}",
            params={"limit": limit},
        )
        return data.get("data", [])

    def get_top_traders(self, chain: str, contract_address: str, limit: int = 20) -> list[dict]:
        """Top traders (by PnL) for a token in the last 24 h."""
        data = self._get(
            f"/tokens/{chain}/{contract_address}/top_traders",
            params={"limit": limit},
        )
        return data.get("data", [])

    # ------------------------------------------------------------------
    # Node.js skill runner (for complex multi-step skill flows)
    # ------------------------------------------------------------------
    def run_skill(self, skill_name: str, params: dict) -> dict:
        """
        Execute a GMGN skill via the Node.js runner.

        Parameters
        ----------
        skill_name : folder name under gmgn-skills/skills/, e.g. "gmgn-token"
        params     : dict of parameters passed as JSON to the skill
        """
        skill_dir = _GMGN_ROOT / "skills" / skill_name
        if not skill_dir.exists():
            return {"error": f"Skill '{skill_name}' not found in {_GMGN_ROOT / 'skills'}"}

        node_index = _GMGN_ROOT / "src" / "index.js"
        if not node_index.exists():
            return {"error": "gmgn-skills Node entry point not found. Run 'npm install' in gmgn-skills."}

        try:
            result = subprocess.run(
                ["node", str(node_index), skill_name, json.dumps(params)],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(_GMGN_ROOT),
            )
            if result.returncode != 0:
                return {"error": result.stderr.strip()}
            return json.loads(result.stdout) if result.stdout.strip() else {}
        except FileNotFoundError:
            return {"error": "Node.js not found. Install Node.js to use GMGN skill runner."}
        except subprocess.TimeoutExpired:
            return {"error": "GMGN skill timed out after 30 seconds."}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    # SignalForge integration helpers
    # ------------------------------------------------------------------
    def solana_narrative_for_xai(self) -> str:
        """
        Pull trending Solana tokens and format them as a text block
        for XAIAdapter.solana_narrative().
        """
        tokens = self.get_trending_tokens(chain="sol", timeframe="1h", limit=10)
        if not tokens:
            return "No trending Solana token data available."
        lines = ["Top-10 Trending Solana Tokens (1h):"]
        for i, t in enumerate(tokens[:10], 1):
            symbol = t.get("symbol") or t.get("name") or "?"
            price_change = t.get("price_change_1h") or t.get("change_1h") or "?"
            volume = t.get("volume_1h") or t.get("volume") or "?"
            lines.append(f"  {i}. {symbol}  Δ={price_change}  vol={volume}")
        return "\n".join(lines)
