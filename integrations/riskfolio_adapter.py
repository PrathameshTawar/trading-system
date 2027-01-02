"""
riskfolio_adapter.py
====================
Integrates dcajasn/Riskfolio-Lib into SignalForge for advanced portfolio
optimisation: mean-variance, CVaR (Conditional Value-at-Risk), HRP
(Hierarchical Risk Parity), and risk-budget portfolios.

This replaces or augments SignalForge's internal equal-weight and ML-weight
allocation with institutional-grade optimisation.

Install:  pip install riskfolio-lib
  -or-    pip install -e e:/quant/libs/Riskfolio-Lib

Usage
-----
    from integrations.riskfolio_adapter import RiskfolioAdapter
    import pandas as pd

    # returns: DataFrame (dates × symbols), each cell = daily return
    adapter = RiskfolioAdapter()
    weights = adapter.hrp_weights(returns_df)
    print(weights)   # Series: symbol -> weight
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_RISKFOLIO_ROOT = Path(__file__).parent.parent.parent / "libs" / "Riskfolio-Lib"
if str(_RISKFOLIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_RISKFOLIO_ROOT))

try:
    import riskfolio as rp  # type: ignore[import]
    _RISKFOLIO_AVAILABLE = True
except ImportError:
    _RISKFOLIO_AVAILABLE = False


def _require_riskfolio() -> None:
    if not _RISKFOLIO_AVAILABLE:
        raise ImportError(
            "Riskfolio-Lib not installed. Run: pip install riskfolio-lib"
        )


class RiskfolioAdapter:
    """
    Portfolio optimisation via Riskfolio-Lib.

    All methods accept a pandas DataFrame of *daily returns*
    (rows = dates, columns = symbols) and return a Series of weights
    that sum to 1.0 (long-only unless noted).
    """

    # ------------------------------------------------------------------
    # Mean-Variance (Markowitz) – minimise variance for target return
    # ------------------------------------------------------------------
    def mean_variance_weights(
        self,
        returns,  # pd.DataFrame
        objective: str = "MinRisk",
        risk_measure: str = "MV",
    ):
        """
        Classic mean-variance optimisation.

        Parameters
        ----------
        returns      : daily returns DataFrame
        objective    : "MinRisk" | "MaxRet" | "Sharpe" | "ERC"
        risk_measure : "MV" | "CVaR" | "WCVaR" | "CDaR" | "EDaR"

        Returns
        -------
        pd.Series of weights indexed by symbol
        """
        _require_riskfolio()
        import numpy as np

        port = rp.Portfolio(returns=returns)
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        w = port.optimization(
            model="Classic",
            rm=risk_measure,
            obj=objective,
            rf=0,
            l=0,
            hist=True,
        )
        return w.squeeze()

    # ------------------------------------------------------------------
    # HRP – Hierarchical Risk Parity
    # ------------------------------------------------------------------
    def hrp_weights(
        self,
        returns,  # pd.DataFrame
        codependence: str = "pearson",
        linkage: str = "ward",
        risk_measure: str = "MV",
    ):
        """
        Hierarchical Risk Parity allocation.
        More robust than mean-variance when assets are correlated.

        Returns
        -------
        pd.Series of weights
        """
        _require_riskfolio()
        port = rp.HCPortfolio(returns=returns)
        w = port.optimization(
            model="HRP",
            codependence=codependence,
            rm=risk_measure,
            linkage=linkage,
            max_k=10,
            leaf_order=True,
        )
        return w.squeeze()

    # ------------------------------------------------------------------
    # CVaR – Conditional Value-at-Risk minimisation
    # ------------------------------------------------------------------
    def cvar_weights(
        self,
        returns,  # pd.DataFrame
        alpha: float = 0.05,
    ):
        """
        Minimise CVaR at confidence level (1 - alpha).
        Default alpha=0.05 targets 95% CVaR (expected shortfall).

        Returns
        -------
        pd.Series of weights
        """
        _require_riskfolio()
        port = rp.Portfolio(returns=returns)
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        port.alpha = alpha
        w = port.optimization(
            model="Classic",
            rm="CVaR",
            obj="MinRisk",
            rf=0,
            l=0,
            hist=True,
        )
        return w.squeeze()

    # ------------------------------------------------------------------
    # Risk Budget (Equal Risk Contribution)
    # ------------------------------------------------------------------
    def risk_budget_weights(self, returns):  # pd.DataFrame
        """
        Equal Risk Contribution (ERC) portfolio – each asset contributes
        the same amount to total portfolio variance.

        Returns
        -------
        pd.Series of weights
        """
        _require_riskfolio()
        port = rp.Portfolio(returns=returns)
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        w = port.optimization(
            model="Classic",
            rm="MV",
            obj="ERC",
            rf=0,
            l=0,
            hist=True,
        )
        return w.squeeze()

    # ------------------------------------------------------------------
    # SignalForge integration: blend ML signal weights with Riskfolio
    # ------------------------------------------------------------------
    def blend_with_signals(
        self,
        returns,            # pd.DataFrame
        signal_weights,     # pd.Series: symbol -> ML score (raw, not normalised)
        method: str = "hrp",
        signal_alpha: float = 0.5,
    ):
        """
        Combine Riskfolio risk-based weights with SignalForge ML signal weights.

        Parameters
        ----------
        returns        : daily returns DataFrame
        signal_weights : raw ML weights from SignalForge score_universe()
        method         : "hrp" | "mv" | "cvar" | "erc"
        signal_alpha   : blend weight for signals (1-signal_alpha for risk weights)

        Returns
        -------
        pd.Series of blended weights (sums to 1, long-only)
        """
        import pandas as pd

        if method == "hrp":
            risk_w = self.hrp_weights(returns)
        elif method == "cvar":
            risk_w = self.cvar_weights(returns)
        elif method == "erc":
            risk_w = self.risk_budget_weights(returns)
        else:
            risk_w = self.mean_variance_weights(returns)

        # Align on common symbols
        symbols = list(set(risk_w.index) & set(signal_weights.index))
        if not symbols:
            return risk_w

        sig = signal_weights[symbols].clip(lower=0)
        sig = sig / sig.sum() if sig.sum() > 0 else sig
        rk = risk_w[symbols]
        rk = rk / rk.sum() if rk.sum() > 0 else rk

        blended = signal_alpha * sig + (1 - signal_alpha) * rk
        blended = blended / blended.sum()
        return blended

    def is_available(self) -> bool:
        return _RISKFOLIO_AVAILABLE
