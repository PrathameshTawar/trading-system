"""
orchestrator.py
===============
SignalForge Unified Orchestrator
---------------------------------
Ties all nine external libraries into SignalForge's daily workflow:

  Morning brief   → TradingMCP market snapshot + LLM commentary
  Signal scoring  → SignalForge ML model (existing pipeline)
  Portfolio alloc → Riskfolio-Lib optimisation (HRP / CVaR)
  Crypto overlay  → GMGN trending tokens + Solana rug checks
  Crypto tracking → rotki net-value history
  News scraping   → browser-use (async web browser)
  LLM narration   → LLMAdapter (auto-selects Grok / Gemini / Claude / ChatGPT)

Usage
-----
    from integrations.orchestrator import Orchestrator

    orch = Orchestrator()
    report = orch.daily_report()        # runs full morning workflow
    print(report["summary"])

    # Or run individual modules:
    print(orch.market_snapshot())
    print(orch.optimise_portfolio(returns_df, signal_weights))
    print(orch.solana_risk_screen(mints=["So1111...", "EPjFW..."]))
"""
from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Internal SignalForge imports
# ---------------------------------------------------------------------------
from signalforge.live.score import score_universe, write_signals
from signalforge.live.paper import load_ledger
from signalforge.live.artifacts import load_bundle

# ---------------------------------------------------------------------------
# External library adapters
# ---------------------------------------------------------------------------
from integrations.llm_adapter import LLMAdapter
from integrations.xai_adapter import XAIAdapter          # backward compat shim
from integrations.tradingmcp_adapter import TradingMCPAdapter
from integrations.riskfolio_adapter import RiskfolioAdapter
from integrations.gmgn_adapter import GMGNAdapter
from integrations.solana_adapter import SolanaAdapter
from integrations.rotki_adapter import RotkiAdapter
# BrowserAdapter is async-heavy – imported on demand
# from integrations.browser_adapter import BrowserAdapter


_PROJECT_ROOT = Path(__file__).parent.parent


class Orchestrator:
    """
    Daily workflow orchestrator.

    Parameters
    ----------
    model_dir     : path to frozen SignalForge model bundle
    market_data   : path to EOD market CSV
    ledger_path   : path to paper trading ledger JSON
    """

    def __init__(
        self,
        model_dir: str = "models",
        market_data: str = "data/eod.csv",
        ledger_path: str = "paper/ledger.json",
    ) -> None:
        self.model_dir = _PROJECT_ROOT / model_dir
        self.market_data = _PROJECT_ROOT / market_data
        self.ledger_path = _PROJECT_ROOT / ledger_path

        # Lazy-init adapters
        self._llm: LLMAdapter | None = None
        self._mcp: TradingMCPAdapter | None = None
        self._riskfolio: RiskfolioAdapter | None = None
        self._gmgn: GMGNAdapter | None = None
        self._solana: SolanaAdapter | None = None
        self._rotki: RotkiAdapter | None = None

    # ------------------------------------------------------------------
    # Adapter accessors (lazy init)
    # ------------------------------------------------------------------
    @property
    def llm(self) -> LLMAdapter:
        if self._llm is None:
            self._llm = LLMAdapter()
        return self._llm

    # Keep xai as an alias so any code referencing orch.xai still works
    @property
    def xai(self) -> LLMAdapter:
        return self.llm

    @property
    def mcp(self) -> TradingMCPAdapter:
        if self._mcp is None:
            self._mcp = TradingMCPAdapter()
        return self._mcp

    @property
    def riskfolio(self) -> RiskfolioAdapter:
        if self._riskfolio is None:
            self._riskfolio = RiskfolioAdapter()
        return self._riskfolio

    @property
    def gmgn(self) -> GMGNAdapter:
        if self._gmgn is None:
            self._gmgn = GMGNAdapter()
        return self._gmgn

    @property
    def solana(self) -> SolanaAdapter:
        if self._solana is None:
            self._solana = SolanaAdapter()
        return self._solana

    @property
    def rotki(self) -> RotkiAdapter:
        if self._rotki is None:
            self._rotki = RotkiAdapter()
        return self._rotki

    # ------------------------------------------------------------------
    # 1. Market snapshot  (TradingMCP + xAI)
    # ------------------------------------------------------------------
    def market_snapshot(
        self,
        symbols: list[str] | None = None,
        with_commentary: bool = True,
    ) -> dict:
        """
        Pull global market snapshot and optionally generate xAI commentary.
        """
        snapshot = self.mcp.get_market_snapshot(symbols)
        btc = self.mcp.get_bitcoin_pulse()

        result: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market_snapshot": snapshot,
            "bitcoin_pulse": btc,
        }

        if with_commentary and self.llm.is_available():
            text = json.dumps({"snapshot": snapshot, "btc": btc}, indent=2, default=str)
            result["llm_commentary"] = self.llm.market_commentary(text)
            result["llm_provider"] = self.llm.provider

        return result

    # ------------------------------------------------------------------
    # 2. SignalForge score + Riskfolio optimisation
    # ------------------------------------------------------------------
    def score_and_optimise(
        self,
        optimisation_method: str = "hrp",
        signal_alpha: float = 0.4,
    ) -> dict:
        """
        Score the frozen SignalForge model, then refine portfolio weights
        with Riskfolio-Lib.

        Parameters
        ----------
        optimisation_method : "hrp" | "mv" | "cvar" | "erc"
        signal_alpha        : blend weight for ML signals vs risk-based weights

        Returns
        -------
        dict with keys: signals, riskfolio_weights, blended_weights, drift_reports
        """
        if not self.market_data.exists():
            return {"error": f"Market data not found: {self.market_data}"}
        if not self.model_dir.exists():
            return {"error": f"Model bundle not found: {self.model_dir}"}

        try:
            from signalforge.ingestion.csv_loader import load_market_csvs
            import pandas as pd

            df = load_market_csvs(str(self.market_data))
            bundle = load_bundle(str(self.model_dir))
            signals, drift_reports, high_drift = score_universe(df, bundle)

            result: dict[str, Any] = {
                "signals": signals.to_dict("records") if not signals.empty else [],
                "drift_reports": drift_reports,
                "high_drift": high_drift,
            }

            # Riskfolio optimisation (requires enough history)
            if self.riskfolio.is_available() and not high_drift:
                try:
                    # Build returns matrix from the market dataframe
                    pivot = df.pivot(index="timestamp", columns="symbol", values="adj_close") \
                              if "adj_close" in df.columns else \
                              df.pivot(index="timestamp", columns="symbol", values="close")
                    returns = pivot.pct_change().dropna()

                    if returns.shape[0] >= 30:
                        sig_w = signals.set_index("symbol")["weight"] \
                                if not signals.empty else pd.Series(dtype=float)

                        blended = self.riskfolio.blend_with_signals(
                            returns, sig_w,
                            method=optimisation_method,
                            signal_alpha=signal_alpha,
                        )
                        result["riskfolio_weights"] = self.riskfolio \
                            .__getattribute__(f"{'hrp' if optimisation_method == 'hrp' else optimisation_method}_weights")(returns) \
                            .to_dict() if hasattr(self.riskfolio, f"{optimisation_method}_weights") else {}
                        result["blended_weights"] = blended.to_dict()
                except Exception as exc:  # noqa: BLE001
                    result["riskfolio_error"] = str(exc)

            return result

        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "traceback": traceback.format_exc()}

    # ------------------------------------------------------------------
    # 3. Solana risk screen  (GMGN + solana-rugchecker)
    # ------------------------------------------------------------------
    def solana_risk_screen(
        self,
        mints: list[str] | None = None,
        auto_fetch_trending: bool = True,
    ) -> dict:
        """
        Screen Solana tokens for rug-pull risk.

        If mints is not supplied and auto_fetch_trending=True, fetches the
        current top-10 trending Solana tokens from GMGN first.
        """
        result: dict[str, Any] = {}

        # Trending tokens via GMGN
        trending_narrative = self.gmgn.solana_narrative_for_xai()
        result["gmgn_trending"] = trending_narrative

        # Rug check each mint
        if mints:
            checks = self.solana.batch_rug_check(mints)
            result["rug_checks"] = dict(zip(mints, checks))
        elif auto_fetch_trending:
            raw = self.gmgn.get_trending_tokens("sol", "1h", 5)
            auto_mints = [t.get("address") or t.get("mint") or "" for t in raw if t.get("address") or t.get("mint")]
            if auto_mints:
                checks = self.solana.batch_rug_check(auto_mints)
                result["rug_checks"] = dict(zip(auto_mints, checks))

        # LLM narrative
        if self.llm.is_available():
            result["llm_narrative"] = self.llm.solana_narrative(trending_narrative)
            result["llm_provider"] = self.llm.provider

        return result

    # ------------------------------------------------------------------
    # 4. Crypto portfolio overlay  (rotki)
    # ------------------------------------------------------------------
    def crypto_portfolio_status(self) -> dict:
        """
        Fetch total portfolio and net-value history from rotki.
        Returns {"error": ...} if rotki is not running.
        """
        if not self.rotki.is_running():
            return {
                "error": "rotki backend not running. Start with: "
                         "python -m rotkehlchen --rest-api-port 4242"
            }
        return {
            "balances": self.rotki.get_balances(),
            "equity_curve": self.rotki.crypto_equity_curve(),
        }

    # ------------------------------------------------------------------
    # 5. Full daily report
    # ------------------------------------------------------------------
    def daily_report(
        self,
        include_solana: bool = True,
        include_crypto_portfolio: bool = False,
        optimisation_method: str = "hrp",
    ) -> dict:
        """
        Run the complete morning workflow and return a unified report dict.

        Steps
        -----
        1. Global market snapshot (TradingMCP + xAI)
        2. NSE news sentiment (TradingMCP)
        3. SignalForge signal scoring + Riskfolio optimisation
        4. Solana on-chain risk screen (GMGN + rug checker)  [optional]
        5. Crypto portfolio equity from rotki                [optional]
        6. xAI narrative summary of the full report

        Returns
        -------
        dict with all module outputs plus a top-level "summary" key
        """
        report: dict[str, Any] = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # 1. Market snapshot
        try:
            report["market"] = self.market_snapshot(with_commentary=False)
        except Exception as exc:  # noqa: BLE001
            report["market"] = {"error": str(exc)}

        # 2. News sentiment for NSE
        try:
            report["nse_sentiment"] = self.mcp.get_sentiment("NSE India equities")
        except Exception as exc:  # noqa: BLE001
            report["nse_sentiment"] = {"error": str(exc)}

        # 3. Signals + portfolio optimisation
        try:
            report["signals"] = self.score_and_optimise(optimisation_method=optimisation_method)
        except Exception as exc:  # noqa: BLE001
            report["signals"] = {"error": str(exc)}

        # 4. Solana risk screen
        if include_solana:
            try:
                report["solana"] = self.solana_risk_screen()
            except Exception as exc:  # noqa: BLE001
                report["solana"] = {"error": str(exc)}

        # 5. Crypto portfolio
        if include_crypto_portfolio:
            try:
                report["crypto_portfolio"] = self.crypto_portfolio_status()
            except Exception as exc:  # noqa: BLE001
                report["crypto_portfolio"] = {"error": str(exc)}

        # 6. LLM overall summary
        if self.llm.is_available():
            try:
                # Build a compact representation for the LLM
                compact = {
                    "market_indices": report.get("market", {}).get("market_snapshot", {}),
                    "bitcoin": report.get("market", {}).get("bitcoin_pulse", {}),
                    "top_signals": report.get("signals", {}).get("signals", [])[:5],
                    "solana_trending": report.get("solana", {}).get("gmgn_trending", ""),
                }
                report["llm_provider"] = self.llm.describe()
                report["summary"] = self.llm.chat(
                    json.dumps(compact, indent=2, default=str),
                    system=(
                        "You are a chief investment officer. Given the following morning "
                        "data covering global markets, NSE signals, and Solana crypto, "
                        "write a concise 3-paragraph executive brief covering key risks, "
                        "top opportunities, and recommended focus areas for today."
                    ),
                )
            except Exception as exc:  # noqa: BLE001
                report["summary"] = f"[LLM summary unavailable: {exc}]"
        else:
            report["summary"] = (
                "No LLM key found. Set any of: "
                "XAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY. "
                "Raw data is available in this report dict."
            )

        return report

    # ------------------------------------------------------------------
    # 6. Convenience: print daily report to console
    # ------------------------------------------------------------------
    def print_daily_report(self, **kwargs: Any) -> None:
        report = self.daily_report(**kwargs)
        print("\n" + "=" * 70)
        print("  SignalForge Daily Report —", report["generated_at"])
        print("=" * 70)

        print("\n[SUMMARY]")
        print(report.get("llm_provider", ""))
        print(report.get("summary", ""))

        print("\n[SIGNALS]")
        signals_data = report.get("signals", {})
        for sig in signals_data.get("signals", [])[:10]:
            print(f"  {sig.get('symbol', '?'):15s}  weight={sig.get('weight', 0):.4f}")
        if "blended_weights" in signals_data:
            print("\n  Riskfolio-blended weights:")
            for sym, w in list(signals_data["blended_weights"].items())[:10]:
                print(f"  {sym:15s}  {w:.4f}")

        print("\n[SOLANA TRENDING]")
        print(report.get("solana", {}).get("gmgn_trending", "N/A"))

        print("\n[BITCOIN PULSE]")
        btc = report.get("market", {}).get("bitcoin_pulse", {})
        print(json.dumps(btc, indent=2, default=str)[:400])
        print("=" * 70 + "\n")
