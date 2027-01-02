"""
rotki_adapter.py
================
Integrates rotki/rotki into SignalForge for crypto portfolio tracking,
PnL calculation, and tax reporting.

rotki exposes a REST API when its backend is running locally.
This adapter wraps that HTTP API so SignalForge agents can query:
  - Total portfolio value (fiat + crypto)
  - Per-asset balances
  - Trade history and PnL
  - Blockchain transaction history

rotki backend launch:
    cd e:/quant/libs/rotki
    pip install -e .
    python -m rotkehlchen --rest-api-port 4242 --no-corsmiddleware

Environment variables
---------------------
  ROTKI_HOST : default "http://localhost:4242"
  ROTKI_USER : rotki username (created at first launch)
  ROTKI_PASS : rotki password

Usage
-----
    from integrations.rotki_adapter import RotkiAdapter
    rotki = RotkiAdapter()
    rotki.login()
    print(rotki.get_balances())
    print(rotki.get_pnl_report(from_ts=1700000000, to_ts=1800000000))
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.parse
from typing import Any


class RotkiAdapter:
    """
    REST API client for the rotki backend.
    All calls return plain dicts. An {"error": ...} key signals failure.
    """

    def __init__(
        self,
        host: str | None = None,
        username: str | None = None,
        password: str | None = None,
    ) -> None:
        self.host = (host or os.environ.get("ROTKI_HOST", "http://localhost:4242")).rstrip("/")
        self.username = username or os.environ.get("ROTKI_USER", "")
        self.password = password or os.environ.get("ROTKI_PASS", "")
        self._session_token: str | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
    ) -> dict:
        url = f"{self.host}/api/1{path}"
        data = json.dumps(body).encode() if body else None
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._session_token:
            headers["Rotki-Session"] = self._session_token

        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.request.HTTPError as exc:
            raw = exc.read().decode() if exc.fp else str(exc)
            try:
                return json.loads(raw)
            except Exception:
                return {"error": raw}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def _get(self, path: str, params: dict | None = None) -> dict:
        if params:
            path = f"{path}?{urllib.parse.urlencode(params)}"
        return self._request("GET", path)

    def _post(self, path: str, body: dict | None = None) -> dict:
        return self._request("POST", path, body)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------
    def login(self, username: str | None = None, password: str | None = None) -> dict:
        """
        Login to rotki and store the session token.
        """
        username = username or self.username
        password = password or self.password
        if not username or not password:
            return {"error": "Set ROTKI_USER and ROTKI_PASS or pass username/password to login()."}

        result = self._post(
            f"/users/{username}",
            {"action": "login", "password": password, "sync_approval": "unknown"},
        )
        if "result" in result and result.get("result"):
            self._session_token = result["result"].get("rotki_premium_key") or ""
        return result

    def logout(self) -> dict:
        """Logout from rotki."""
        if not self.username:
            return {"error": "Not logged in."}
        result = self._post(f"/users/{self.username}", {"action": "logout"})
        self._session_token = None
        return result

    # ------------------------------------------------------------------
    # Balances
    # ------------------------------------------------------------------
    def get_balances(self, save_data: bool = False) -> dict:
        """
        Fetch total portfolio balances across all connected accounts.
        Returns fiat totals and per-asset breakdown.
        """
        return self._get("/balances", {"save_data": str(save_data).lower()})

    def get_blockchain_balances(self, blockchain: str = "ETH") -> dict:
        """
        Fetch balances on a specific blockchain.

        Parameters
        ----------
        blockchain : "ETH" | "BTC" | "SOL" | "AVAX" | etc.
        """
        return self._get(f"/blockchains/{blockchain}/balances")

    def get_exchange_balances(self, exchange: str = "binance") -> dict:
        """
        Fetch balances from a connected exchange.

        Parameters
        ----------
        exchange : "binance" | "kraken" | "coinbase" | "ftx" | etc.
        """
        return self._get(f"/exchanges/balances/{exchange}")

    # ------------------------------------------------------------------
    # Trade history & PnL
    # ------------------------------------------------------------------
    def get_trades(
        self,
        from_timestamp: int | None = None,
        to_timestamp: int | None = None,
        limit: int = 50,
    ) -> dict:
        """
        Fetch trade history from all connected sources.

        Parameters
        ----------
        from_timestamp : Unix timestamp start
        to_timestamp   : Unix timestamp end
        limit          : max trades to return
        """
        params: dict[str, Any] = {"limit": limit, "offset": 0}
        if from_timestamp:
            params["from_timestamp"] = from_timestamp
        if to_timestamp:
            params["to_timestamp"] = to_timestamp
        return self._get("/trades", params)

    def get_pnl_report(
        self,
        from_ts: int,
        to_ts: int,
    ) -> dict:
        """
        Generate a PnL report for the given time range.

        Parameters
        ----------
        from_ts : Unix timestamp start (e.g. 1672531200 = 2023-01-01)
        to_ts   : Unix timestamp end

        Note: This triggers a background task; poll get_pnl_status() for completion.
        """
        return self._get(
            "/history/events",
            {"from_timestamp": from_ts, "to_timestamp": to_ts},
        )

    def get_asset_movements(self, limit: int = 50) -> dict:
        """Fetch deposits and withdrawals."""
        return self._get("/asset_movements", {"limit": limit, "offset": 0})

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def get_net_value_history(self) -> dict:
        """
        Historical total net value over time (useful for equity curve).
        """
        return self._get("/statistics/netvalue")

    def get_asset_value_distribution(self) -> dict:
        """Breakdown of portfolio value by asset."""
        return self._get("/statistics/asset_value_distribution")

    def get_location_value_distribution(self) -> dict:
        """Breakdown of portfolio value by location (exchange, wallet, etc.)."""
        return self._get("/statistics/location_value_distribution")

    # ------------------------------------------------------------------
    # SignalForge integration helpers
    # ------------------------------------------------------------------
    def crypto_equity_curve(self) -> dict:
        """
        Fetch net value history and return in a format compatible with
        SignalForge's performance_summary display.
        """
        history = self.get_net_value_history()
        return {
            "source": "rotki",
            "description": "Crypto portfolio net value history (USD)",
            "data": history,
        }

    def is_running(self) -> bool:
        """Check if the rotki backend is up."""
        try:
            result = self._get("/ping")
            return result.get("result") is True or "result" in result
        except Exception:  # noqa: BLE001
            return False
