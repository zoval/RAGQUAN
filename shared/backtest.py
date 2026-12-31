from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    daily_returns: pd.Series
    gross_daily_returns: pd.Series
    rebalance_turnovers: pd.Series
    net_annualized_return: float
    net_cumulative_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    mean_one_way_turnover: float
    annualized_turnover: float
    total_cost_drag: float


def compute_equal_weights(tickers: Sequence[str]) -> pd.Series:
    ticker_list = list(tickers)
    if not ticker_list:
        raise ValueError("tickers must be non-empty.")
    if len(set(ticker_list)) != len(ticker_list):
        raise ValueError("tickers must not contain duplicates.")
    weight = 1.0 / len(ticker_list)
    return pd.Series(
        np.full(len(ticker_list), weight, dtype=np.float64),
        index=pd.Index(ticker_list, name="ticker"),
        dtype=np.float64,
    )


def compute_quant_weights(
    fundamentals_df: pd.DataFrame,
    value_col: str = "book_to_market",
    secondary_value_col: str = "earnings_to_price",
    quality_col: str = "gross_profitability",
) -> pd.Series:
    if fundamentals_df.empty:
        raise ValueError("fundamentals_df must not be empty.")

    if "ticker" in fundamentals_df.columns:
        df = fundamentals_df.set_index("ticker")
    else:
        df = fundamentals_df.copy()

    if df.index.has_duplicates:
        raise ValueError("fundamentals_df contains duplicate tickers for a single cross-section.")

    def _clean_factor(col_name: str) -> pd.Series:
        if col_name not in df.columns:
            return pd.Series(np.nan, index=df.index, dtype=np.float64)
        vals = pd.to_numeric(df[col_name], errors="coerce").astype(np.float64)
        return vals.replace([np.inf, -np.inf], np.nan)

    bm = _clean_factor(value_col)
    ep = _clean_factor(secondary_value_col)
    gp = _clean_factor(quality_col)

    bm_rank = bm.rank(pct=True, ascending=True)
    ep_rank = ep.rank(pct=True, ascending=True)
    # Use E/P cross-sectional percentile only when B/M is unavailable.
    value_score = bm_rank.where(bm_rank.notna(), ep_rank)
    quality_score = gp.rank(pct=True, ascending=True)

    eligible_mask = value_score.notna() | quality_score.notna()
    if not eligible_mask.any():
        raise ValueError("No eligible tickers with at least one valid value or quality factor.")

    v_elig = value_score[eligible_mask].fillna(0.5)
    q_elig = quality_score[eligible_mask].fillna(0.5)
    composite = 0.5 * v_elig + 0.5 * q_elig

    weights = composite / float(composite.sum())
    weights.index.name = "ticker"
    return weights.astype(np.float64)


def apply_multiplicative_tilt(
    w_quant: pd.Series,
    signal_scores: pd.Series,
    alpha: float = 0.5,
) -> pd.Series:
    if w_quant.empty:
        raise ValueError("w_quant must not be empty.")
    if alpha < 0.0 or (1.0 - alpha) <= 0.0:
        raise ValueError("alpha must satisfy alpha >= 0.0 and 1.0 - alpha > 0.0.")

    base = w_quant.astype(np.float64)
    if not np.isfinite(base.to_numpy()).all() or (base <= 0.0).any():
        raise ValueError("w_quant weights must be finite and strictly positive.")

    aligned_scores = (
        pd.to_numeric(signal_scores.reindex(base.index), errors="coerce")
        .fillna(0.0)
        .astype(np.float64)
    )
    multipliers = 1.0 + alpha * aligned_scores
    if not np.isfinite(multipliers.to_numpy()).all() or (multipliers <= 0.0).any():
        raise ValueError("Tilt multipliers 1.0 + alpha * signal_score must be finite and > 0.")

    w_raw = base * multipliers
    w_norm = w_raw / float(w_raw.sum())
    w_norm.index.name = w_quant.index.name
    return w_norm.astype(np.float64)


def compute_one_way_turnover(w_target: pd.Series, w_pre_rebalance: pd.Series) -> float:
    all_tickers = w_target.index.union(w_pre_rebalance.index)
    target = w_target.reindex(all_tickers, fill_value=0.0).fillna(0.0).astype(np.float64)
    pre = w_pre_rebalance.reindex(all_tickers, fill_value=0.0).fillna(0.0).astype(np.float64)
    return 0.5 * float(np.abs(target - pre).sum())


def _normalize_date_str(value: object) -> str:
    if isinstance(value, str):
        return value[:10]
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value)[:10]


def _normalize_weights(weights: pd.Series) -> pd.Series:
    if weights.empty:
        raise ValueError("Target weight series must not be empty.")
    cleaned = weights.astype(np.float64).copy()
    if not np.isfinite(cleaned.to_numpy()).all():
        raise ValueError("Target weights must be finite.")
    total = float(cleaned.sum())
    if total <= 0.0:
        raise ValueError("Target weights must sum to a positive value.")
    return cleaned / total


def run_backtest(
    prices_df: pd.DataFrame,
    target_weights_by_date: Mapping[str, pd.Series],
    cost_bps: float = 10.0,
    rf_annual: float = 0.0,
    charge_initial_turnover: bool = False,
) -> BacktestResult:
    if prices_df.empty:
        raise ValueError("prices_df must not be empty.")
    if not target_weights_by_date:
        raise ValueError("target_weights_by_date must not be empty.")

    prices = prices_df.copy()
    prices["date_str"] = prices["date"].map(_normalize_date_str)
    returns_wide = prices.pivot(index="date_str", columns="ticker", values="daily_return").sort_index()

    normalized_targets = {
        _normalize_date_str(dt): _normalize_weights(w)
        for dt, w in target_weights_by_date.items()
    }
    rebalance_dates = sorted(normalized_targets.keys())
    available_dates = set(returns_wide.index)
    missing_dates = [dt for dt in rebalance_dates if dt not in available_dates]
    if missing_dates:
        raise ValueError(f"Rebalance dates missing from prices_df: {missing_dates}")

    t0 = rebalance_dates[0]
    sim_dates = [dt for dt in returns_wide.index if dt >= t0]
    rebalance_set = set(rebalance_dates[1:])
    cost_rate = float(cost_bps) / 10_000.0

    gross_returns = pd.Series(0.0, index=pd.Index(sim_dates, name="date"), dtype=np.float64)
    net_returns = pd.Series(0.0, index=pd.Index(sim_dates, name="date"), dtype=np.float64)
    turnover_records: dict[str, float] = {}

    # Enter initial holdings at t_0 close so t_0 earns zero gross return.
    current_weights = normalized_targets[t0]
    gross_returns.iloc[0] = 0.0
    net_returns.iloc[0] = -(0.5 * cost_rate) if charge_initial_turnover else 0.0

    for dt in sim_dates[1:]:
        day_returns = returns_wide.loc[dt].reindex(current_weights.index).astype(np.float64)
        valid_mask = np.isfinite(day_returns.to_numpy())
        w_valid_sum = float(current_weights.iloc[valid_mask].sum()) if valid_mask.any() else 0.0

        if w_valid_sum > 0.0:
            r_p = float(
                (current_weights.iloc[valid_mask] * day_returns.iloc[valid_mask]).sum() / w_valid_sum
            )
            drifted = current_weights.copy()
            drifted.iloc[valid_mask] = current_weights.iloc[valid_mask] * (1.0 + day_returns.iloc[valid_mask])
            if (~valid_mask).any():
                # Scale missing-return holdings by portfolio return to preserve active weights.
                drifted.iloc[~valid_mask] = current_weights.iloc[~valid_mask] * (1.0 + r_p)
            drifted_sum = float(drifted.sum())
            w_drifted = drifted / drifted_sum if drifted_sum > 0.0 else current_weights.copy()
        else:
            r_p = 0.0
            w_drifted = current_weights.copy()

        gross_returns.loc[dt] = r_p

        if dt in rebalance_set:
            w_target = normalized_targets[dt]
            turnover_k = compute_one_way_turnover(w_target, w_drifted)
            cost_k = turnover_k * cost_rate
            turnover_records[dt] = turnover_k
            net_returns.loc[dt] = r_p - cost_k
            current_weights = w_target
        else:
            net_returns.loc[dt] = r_p
            current_weights = w_drifted

    rebalance_turnovers = pd.Series(turnover_records, dtype=np.float64)
    rebalance_turnovers.index.name = "rebalance_date"

    n_days = len(net_returns)
    net_wealth_end = float((1.0 + net_returns).prod())
    gross_wealth_end = float((1.0 + gross_returns).prod())
    net_cumulative_return = net_wealth_end - 1.0
    if net_wealth_end <= 0.0:
        net_annualized_return = -1.0
    else:
        net_annualized_return = float(net_wealth_end ** (252.0 / n_days) - 1.0)

    daily_std = float(net_returns.std(ddof=1)) if n_days >= 2 else 0.0
    annualized_volatility = float(daily_std * np.sqrt(252.0))
    if daily_std <= 1e-12 or not np.isfinite(daily_std):
        sharpe_ratio = 0.0
    else:
        sharpe_ratio = float(((float(net_returns.mean()) - rf_annual / 252.0) / daily_std) * np.sqrt(252.0))

    wealth_curve = (1.0 + net_returns).cumprod()
    running_peak = wealth_curve.cummax().clip(lower=1.0)
    drawdowns = wealth_curve / running_peak - 1.0
    max_drawdown = float(drawdowns.min())

    mean_one_way_turnover = float(rebalance_turnovers.mean()) if len(rebalance_turnovers) > 0 else 0.0
    annualized_turnover = mean_one_way_turnover * 4.0
    total_cost_drag = float(gross_wealth_end - net_wealth_end)

    return BacktestResult(
        daily_returns=net_returns,
        gross_daily_returns=gross_returns,
        rebalance_turnovers=rebalance_turnovers,
        net_annualized_return=net_annualized_return,
        net_cumulative_return=net_cumulative_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        mean_one_way_turnover=mean_one_way_turnover,
        annualized_turnover=annualized_turnover,
        total_cost_drag=total_cost_drag,
    )
