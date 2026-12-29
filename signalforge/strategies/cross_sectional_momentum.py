from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from signalforge.backtesting.costs import get_one_way_cost_bps
from signalforge.backtesting.strategy import compute_deflated_sharpe_ratio, compute_sortino
from signalforge.modeling.walk_forward import compute_ic_inference
from signalforge.strategies.base import BaseStrategy
from signalforge.validation.universe_integrity import assess_universe_readiness, filter_eligible_universe


class CrossSectionalMomentumStrategy(BaseStrategy):
    """12-1 Month Cross-Sectional Momentum Research Strategy (Jegadeesh-Titman style).

    Computes exact session-based momentum:
        M_{i,t} = P_{i,t-skip} / P_{i,t-lookback} - 1
    where lookback=252 trading sessions and skip=21 trading sessions.
    Rebalances monthly on the last trading session of each calendar month.
    """

    name = "cross_sectional_momentum_12_1"

    def __init__(
        self,
        lookback_sessions: int = 252,
        skip_sessions: int = 21,
        long_quantile: float = 0.20,
        short_quantile: float = 0.20,
        price_col: str = "adj_close",
    ):
        if lookback_sessions <= skip_sessions:
            raise ValueError("lookback_sessions must be strictly greater than skip_sessions.")
        if not (0.0 < long_quantile <= 0.5) or not (0.0 < short_quantile <= 0.5):
            raise ValueError("Quantiles must be in (0, 0.5].")

        self.lookback_sessions = lookback_sessions
        self.skip_sessions = skip_sessions
        self.long_quantile = long_quantile
        self.short_quantile = short_quantile
        self.price_col = price_col

    def compute_momentum_scores(
        self,
        df: pd.DataFrame,
        membership_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Compute causal 12-1 momentum scores without future-value filling."""
        if df.empty:
            return pd.DataFrame(columns=["timestamp", "symbol", "signal"])

        eligible = filter_eligible_universe(
            df,
            membership_df=membership_df,
            price_col=self.price_col,
        )
        if eligible.empty:
            return pd.DataFrame(columns=["timestamp", "symbol", "signal"])

        px_col = self.price_col if self.price_col in eligible.columns else "close"
        work = eligible.sort_values(["symbol", "timestamp"]).copy()

        def _calc_group(g: pd.DataFrame) -> pd.Series:
            px = g[px_col].astype(float)
            p_recent = px.shift(self.skip_sessions)
            p_past = px.shift(self.lookback_sessions)
            valid = p_recent.notna() & p_past.notna() & (p_recent > 0) & (p_past > 0)
            res = pd.Series(np.nan, index=g.index, dtype=float)
            res.loc[valid] = (p_recent.loc[valid] / p_past.loc[valid]) - 1.0
            return res

        work["signal"] = work.groupby("symbol", group_keys=False).apply(_calc_group)
        return work

    @staticmethod
    def monthly_rebalance_dates(timestamps: pd.Series) -> set[pd.Timestamp]:
        """Return the last available trading session in each calendar month."""
        ts = pd.to_datetime(timestamps).dt.normalize().drop_duplicates().sort_values()
        if ts.empty:
            return set()
        df_dates = pd.DataFrame({"ts": ts, "ym": ts.dt.to_period("M")})
        last_per_month = df_dates.groupby("ym", observed=True)["ts"].max()
        return set(last_per_month.tolist())

    def generate_signals(
        self,
        df: pd.DataFrame,
        membership_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Generate deterministic cross-sectional ranks and monthly-rebalanced target weights."""
        scored = self.compute_momentum_scores(df, membership_df=membership_df)
        if scored.empty:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "symbol",
                    "signal",
                    "rank",
                    "long_weight",
                    "long_short_weight",
                    "is_rebalance_date",
                ]
            )

        scored["timestamp"] = pd.to_datetime(scored["timestamp"]).dt.normalize()
        scored = scored.sort_values(["timestamp", "symbol"]).reset_index(drop=True)

        rebal_dates = self.monthly_rebalance_dates(scored["timestamp"])
        scored["is_rebalance_date"] = scored["timestamp"].isin(rebal_dates)
        scored["rank"] = np.nan
        scored["long_weight"] = 0.0
        scored["long_short_weight"] = 0.0

        # Rank deterministically on each date (ties broken by symbol order because df is sorted by symbol)
        all_dates = sorted(scored["timestamp"].unique())
        prev_long_w: dict[str, float] = {}
        prev_ls_w: dict[str, float] = {}

        for dt in all_dates:
            mask = scored["timestamp"] == dt
            day_df = scored.loc[mask]
            valid_day = day_df[day_df["signal"].notna()].sort_values(
                by=["signal", "symbol"], ascending=[False, True]
            )

            n_valid = len(valid_day)
            if n_valid > 0:
                ranks = np.arange(1, n_valid + 1, dtype=float)
                scored.loc[valid_day.index, "rank"] = ranks

            if dt in rebal_dates:
                if n_valid < 2:
                    prev_long_w = {}
                    prev_ls_w = {}
                else:
                    n_long = max(1, int(math.floor(n_valid * self.long_quantile)))
                    n_short = max(1, int(math.floor(n_valid * self.short_quantile)))
                    if n_long + n_short > n_valid:
                        n_short = max(0, n_valid - n_long)

                    long_syms = valid_day.iloc[:n_long]["symbol"].tolist()
                    short_syms = valid_day.iloc[-n_short:]["symbol"].tolist() if n_short > 0 else []

                    prev_long_w = {s: 1.0 / len(long_syms) for s in long_syms}
                    prev_ls_w = {s: 1.0 / len(long_syms) for s in long_syms}
                    if short_syms:
                        for s in short_syms:
                            prev_ls_w[s] = prev_ls_w.get(s, 0.0) - (1.0 / len(short_syms))

            # Assign active weights to symbols present on dt
            for idx, row in day_df.iterrows():
                sym = row["symbol"]
                scored.loc[idx, "long_weight"] = float(prev_long_w.get(sym, 0.0))
                scored.loc[idx, "long_short_weight"] = float(prev_ls_w.get(sym, 0.0))

        return scored


def backtest_monthly_momentum(
    signals_df: pd.DataFrame,
    weight_col: str = "long_weight",
    cost_bps: float | None = None,
) -> dict[str, Any]:
    """Backtest monthly-rebalanced weights with next-session open execution and drift-adjusted costs."""
    if cost_bps is None:
        cost_bps = get_one_way_cost_bps()

    empty = {
        "gross_return": 0.0,
        "net_return": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "deflated_sharpe": 0.0,
        "max_drawdown": 0.0,
        "turnover": 0.0,
        "yearly_returns": {},
        "net_returns": pd.Series(dtype=float),
        "gross_returns": pd.Series(dtype=float),
    }

    if signals_df.empty or weight_col not in signals_df.columns or "open" not in signals_df.columns:
        return empty

    work = signals_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"]).dt.normalize()
    px = work.pivot(index="timestamp", columns="symbol", values="open").sort_index()
    weights = work.pivot(index="timestamp", columns="symbol", values=weight_col).reindex(px.index).fillna(0.0)
    rebal_flags = work.groupby("timestamp", observed=True)["is_rebalance_date"].any().reindex(px.index).fillna(False)

    rebal_dates = [d for d in px.index if bool(rebal_flags.loc[d]) and (weights.loc[d].abs().sum() > 0)]
    if len(rebal_dates) < 2:
        return empty

    # Next-open execution: signal at rebalance date t_k enters at open(t_k + 1) and exits at open(t_{k+1} + 1)
    all_dates = px.index.tolist()
    date_pos = {d: i for i, d in enumerate(all_dates)}

    gross_list = []
    net_list = []
    turn_list = []
    period_dates = []
    w_prev = pd.Series(0.0, index=px.columns)

    for k in range(len(rebal_dates) - 1):
        d_sig = rebal_dates[k]
        d_next_sig = rebal_dates[k + 1]
        entry_pos = date_pos[d_sig] + 1
        exit_pos = date_pos[d_next_sig] + 1
        if exit_pos >= len(all_dates):
            continue

        entry_px = px.iloc[entry_pos]
        exit_px = px.iloc[exit_pos]
        valid = entry_px.notna() & exit_px.notna() & (entry_px > 0)
        period_ret = pd.Series(0.0, index=px.columns)
        period_ret.loc[valid] = (exit_px.loc[valid] / entry_px.loc[valid]) - 1.0

        w_target = weights.loc[d_sig].fillna(0.0)
        turnover = float((w_target - w_prev).abs().sum())
        cost = turnover * (cost_bps / 10000.0)

        g_ret = float((w_target * period_ret).sum())
        n_ret = g_ret - cost

        gross_list.append(g_ret)
        net_list.append(n_ret)
        turn_list.append(turnover)
        period_dates.append(all_dates[exit_pos])

        # Drift weights to end of holding period
        drifted = w_target * (1.0 + period_ret)
        gross_end = float(drifted.abs().sum())
        w_prev = (drifted / gross_end) if gross_end > 0 else w_target

    if not net_list:
        return empty

    net_s = pd.Series(net_list, index=pd.DatetimeIndex(period_dates))
    gross_s = pd.Series(gross_list, index=pd.DatetimeIndex(period_dates))

    eq_net = (1.0 + net_s).cumprod()
    eq_gross = (1.0 + gross_s).cumprod()
    sd = float(net_s.std(ddof=1)) if len(net_s) > 1 else 0.0
    sharpe = float((net_s.mean() / sd) * np.sqrt(12.0)) if sd > 0 else 0.0
    sortino = compute_sortino(net_s)
    dsr = compute_deflated_sharpe_ratio(net_s, n_trials=41, annualization_factor=np.sqrt(12.0))
    peak = eq_net.cummax()
    max_dd = float(((eq_net - peak) / peak.replace(0, np.nan)).min())

    yearly = {}
    for yr, grp in net_s.groupby(net_s.index.year):
        yearly[str(yr)] = float((1.0 + grp).prod() - 1.0)

    return {
        "gross_return": float(eq_gross.iloc[-1] - 1.0),
        "net_return": float(eq_net.iloc[-1] - 1.0),
        "sharpe": sharpe,
        "sortino": sortino,
        "deflated_sharpe": dsr,
        "max_drawdown": max_dd,
        "turnover": float(np.mean(turn_list)),
        "yearly_returns": yearly,
        "net_returns": net_s,
        "gross_returns": gross_s,
    }


def run_cross_sectional_momentum_research(
    df: pd.DataFrame,
    membership_df: pd.DataFrame | None = None,
    cost_bps: float | None = None,
) -> dict[str, Any]:
    """Run full Milestone 6 research evaluation for 12-1 cross-sectional momentum."""
    if cost_bps is None:
        cost_bps = get_one_way_cost_bps()

    readiness = assess_universe_readiness(df, membership_df=membership_df)
    strat = CrossSectionalMomentumStrategy()
    signals_df = strat.generate_signals(df, membership_df=membership_df)

    # Compute 21-day forward next-open return for monthly IC inference
    work = signals_df.copy()
    work = work.sort_values(["symbol", "timestamp"])
    work["fwd_21d_open"] = work.groupby("symbol", observed=True)["open"].transform(
        lambda s: s.shift(-22) / s.shift(-1) - 1.0
    )
    rebal_only = work[work["is_rebalance_date"] & work["signal"].notna() & work["fwd_21d_open"].notna()]
    ic_inf = compute_ic_inference(rebal_only, "signal", target_col="fwd_21d_open", date_col="timestamp", lags=1)

    bt_long = backtest_monthly_momentum(signals_df, weight_col="long_weight", cost_bps=cost_bps)
    bt_ls = backtest_monthly_momentum(signals_df, weight_col="long_short_weight", cost_bps=cost_bps)

    cost_sweep = {}
    for bps in [0.0, 5.0, 10.0, 13.61, 20.0, 25.0]:
        res_bps = backtest_monthly_momentum(signals_df, weight_col="long_weight", cost_bps=bps)
        cost_sweep[f"{bps:.2f} bps"] = res_bps["sharpe"]

    return {
        "strategy": strat.name,
        "readiness": readiness.to_dict(),
        "ic_inference": ic_inf,
        "long_only": bt_long,
        "long_short_diagnostic": bt_ls,
        "cost_sensitivity_long_only": cost_sweep,
        "signals_df": signals_df,
    }
