"""
solana_adapter.py
=================
Wraps three Solana-focused repos into a single adapter:

  1. degenfrends/solana-rugchecker  – TypeScript rug-pull risk checker (Node.js)
  2. 0xfnzero/sol-trade-sdk         – Rust Solana DEX SDK (via cargo / subprocess)
  3. Shyft-to/solana-defi           – Shyft DeFi data examples (HTTP API)

Environment variables
---------------------
  SOLANA_RPC_URL   – Solana mainnet RPC (defaults to public Helius/Shyft endpoint)
  SHYFT_API_KEY    – Shyft.to API key for DeFi data
  SOL_TRADE_WALLET – base-58 keypair path for sol-trade-sdk order execution

Usage
-----
    from integrations.solana_adapter import SolanaAdapter
    sol = SolanaAdapter()

    # Rug check a token contract
    risk = sol.rug_check("So11111111111111111111111111111111111111112")
    print(risk)

    # Fetch DeFi pool data
    pools = sol.get_defi_pools(dex="raydium", limit=10)
    print(pools)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Any

_LIBS = Path(__file__).parent.parent.parent / "libs"
_RUGCHECKER_ROOT = _LIBS / "solana-rugchecker"
_SOL_TRADE_ROOT  = _LIBS / "sol-trade-sdk"
_SOLANA_DEFI_ROOT = _LIBS / "solana-defi"


class SolanaAdapter:
    """
    Unified Solana on-chain data and risk-checking interface.
    """

    SHYFT_BASE = "https://api.shyft.to/sol/v1"
    DEFAULT_RPC = "https://api.mainnet-beta.solana.com"

    def __init__(
        self,
        rpc_url: str | None = None,
        shyft_api_key: str | None = None,
    ) -> None:
        self.rpc_url = rpc_url or os.environ.get("SOLANA_RPC_URL", self.DEFAULT_RPC)
        self.shyft_api_key = shyft_api_key or os.environ.get("SHYFT_API_KEY", "")

    # ==================================================================
    # 1. Rug-checker  (degenfrends/solana-rugchecker – Node.js)
    # ==================================================================
    def rug_check(self, mint_address: str) -> dict:
        """
        Run the solana-rugchecker Node.js library against a token mint.

        Returns a dict with keys:
          is_rug_pull (bool), risk_score (0-100), checks (list of check results)

        Requires: Node.js + npm/pnpm installed,
                  and `pnpm install` run in solana-rugchecker/
        """
        script = _RUGCHECKER_ROOT / "index.js"
        if not script.exists():
            return {"error": f"solana-rugchecker not found at {script}"}

        node_script = f"""
const {{ RugChecker }} = require('{str(script).replace(chr(92), "/")}');
const checker = new RugChecker('{self.rpc_url}');
checker.check('{mint_address}').then(r => console.log(JSON.stringify(r))).catch(e => console.error(e.message));
"""
        try:
            result = subprocess.run(
                ["node", "-e", node_script],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(_RUGCHECKER_ROOT),
            )
            if result.returncode != 0 or not result.stdout.strip():
                return {"error": result.stderr.strip() or "No output from rug checker"}
            return json.loads(result.stdout)
        except FileNotFoundError:
            return {"error": "Node.js not found. Install Node.js to use solana-rugchecker."}
        except subprocess.TimeoutExpired:
            return {"error": "Rug checker timed out (30 s)."}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def batch_rug_check(self, mint_addresses: list[str]) -> list[dict]:
        """Run rug_check on a list of mint addresses."""
        return [self.rug_check(addr) for addr in mint_addresses]

    # ==================================================================
    # 2. Shyft DeFi data  (Shyft-to/solana-defi examples)
    # ==================================================================
    def _shyft_get(self, path: str, params: dict | None = None) -> dict:
        if not self.shyft_api_key:
            return {"error": "SHYFT_API_KEY not set. Get a free key at shyft.to"}
        url = f"{self.SHYFT_BASE}{path}"
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        try:
            req = urllib.request.Request(
                url, headers={"x-api-key": self.shyft_api_key, "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_defi_pools(self, dex: str = "raydium", limit: int = 10) -> dict:
        """
        Fetch DeFi liquidity pools from Shyft.

        Parameters
        ----------
        dex   : "raydium" | "orca" | "meteora" | "whirlpool"
        limit : number of pools to return
        """
        return self._shyft_get("/defi/pool/get_all", {"dex": dex, "limit": limit})

    def get_token_price(self, mint: str) -> dict:
        """Fetch USD price for a Solana token via Shyft."""
        return self._shyft_get("/token/price", {"token_address": mint, "network": "mainnet-beta"})

    def get_wallet_transactions(self, wallet: str, limit: int = 20) -> dict:
        """Fetch recent transactions for a Solana wallet."""
        return self._shyft_get(
            "/transaction/history",
            {"network": "mainnet-beta", "account": wallet, "limit": limit},
        )

    def get_nft_portfolio(self, wallet: str) -> dict:
        """Fetch NFT holdings of a Solana wallet."""
        return self._shyft_get(
            "/nft/read_all",
            {"network": "mainnet-beta", "wallet": wallet},
        )

    # ==================================================================
    # 3. sol-trade-sdk  (0xfnzero/sol-trade-sdk – Rust binary)
    # ==================================================================
    def _cargo_run(self, example: str, args: list[str]) -> dict:
        """
        Run a sol-trade-sdk Rust example via `cargo run --example <name>`.
        Requires Rust toolchain installed.
        """
        if not (_SOL_TRADE_ROOT / "Cargo.toml").exists():
            return {"error": f"sol-trade-sdk not found at {_SOL_TRADE_ROOT}"}

        keypair_path = os.environ.get("SOL_TRADE_WALLET", "")
        env = {**os.environ, "SOLANA_RPC_URL": self.rpc_url}
        if keypair_path:
            env["WALLET_KEYPAIR_PATH"] = keypair_path

        try:
            result = subprocess.run(
                ["cargo", "run", "--example", example, "--"] + args,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=str(_SOL_TRADE_ROOT),
                env=env,
            )
            output = result.stdout.strip()
            if result.returncode != 0:
                return {"error": result.stderr.strip()}
            try:
                return json.loads(output)
            except Exception:
                return {"output": output}
        except FileNotFoundError:
            return {"error": "Rust/cargo not found. Install Rust toolchain for sol-trade-sdk."}
        except subprocess.TimeoutExpired:
            return {"error": "sol-trade-sdk timed out (120 s)."}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def get_jupiter_quote(
        self,
        input_mint: str,
        output_mint: str,
        amount_lamports: int,
    ) -> dict:
        """
        Get a Jupiter aggregator swap quote via sol-trade-sdk.

        Parameters
        ----------
        input_mint      : source token mint (e.g. SOL = "So1111...")
        output_mint     : destination token mint
        amount_lamports : amount in lamports (1 SOL = 1_000_000_000)
        """
        return self._cargo_run(
            "jupiter_quote",
            [input_mint, output_mint, str(amount_lamports)],
        )

    def get_pump_fun_tokens(self, limit: int = 20) -> dict:
        """Fetch latest Pump.fun token launches via sol-trade-sdk."""
        return self._cargo_run("pump_fun_latest", [str(limit)])

    # ==================================================================
    # Composite helpers for SignalForge
    # ==================================================================
    def assess_token_risk(self, mint: str) -> dict:
        """
        Combined rug-check + price fetch for a Solana token.
        Returns a unified risk assessment dict.
        """
        rug = self.rug_check(mint)
        price = self.get_token_price(mint)
        return {
            "mint": mint,
            "rug_check": rug,
            "price_data": price,
        }
