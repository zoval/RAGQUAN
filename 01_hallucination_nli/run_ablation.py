from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.backtest import (
    BacktestResult,
    apply_multiplicative_tilt,
    compute_equal_weights,
    compute_quant_weights,
    run_backtest,
)
from shared.config import (
    LLM_CUTOFF_DATE,
    SURVIVORSHIP_CAVEAT,
    ExperimentConfig,
    RebalancePoint,
    get_universe,
)
from shared.prices_loader import build_rebalance_schedule
from shared.stats import (
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_diff,
    lo_sharpe_se,
    mcnemar_test,
    two_proportion_z_test,
)

try:
    from .nli_gate import apply_nli_gate_df
except ImportError:
    from nli_gate import apply_nli_gate_df


@dataclass(frozen=True)
class AblationOutputs:
    ablation_summary: pd.DataFrame
    regime_split_summary: pd.DataFrame
    rq3_comparison: dict[str, Any]
    arm_returns: dict[str, pd.Series]


def _normalize_date_str(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value).strip()[:10]


def _atomic_write_df_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".csv")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_df_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".parquet")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _prepare_nli_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "rebalance_date",
                "ticker",
                "raw_score",
                "p_entail",
                "p_neutral",
                "p_contradiction",
                "nli_label",
                "parse_status",
            ]
        )
    out = df.copy()
    out["rebalance_date"] = out["rebalance_date"].map(_normalize_date_str)
    out["ticker"] = out["ticker"].astype(str)
    if "raw_score" not in out.columns and "score" in out.columns:
        out["raw_score"] = out["score"]
    out["raw_score"] = pd.to_numeric(out["raw_score"], errors="coerce").fillna(0.0)
    out["p_entail"] = pd.to_numeric(out["p_entail"], errors="coerce").fillna(0.0)
    out["nli_label"] = out["nli_label"].astype(str).str.strip().str.lower()
    return out.drop_duplicates(subset=["rebalance_date", "ticker"], keep="last")


def _build_date_score_series(
    nli_df: pd.DataFrame,
    r_date_iso: str,
    eligible_tickers: pd.Index,
    tau: float | None = None,
) -> pd.Series:
    if nli_df.empty:
        return pd.Series(0.0, index=eligible_tickers, dtype=np.float64)
    day_df = nli_df[nli_df["rebalance_date"] == r_date_iso]
    if day_df.empty:
        return pd.Series(0.0, index=eligible_tickers, dtype=np.float64)
    if tau is not None:
        scores = apply_nli_gate_df(day_df, tau=tau)
    else:
        scores = day_df["raw_score"].astype(np.float64)
    mapped = pd.Series(scores.to_numpy(dtype=np.float64), index=day_df["ticker"])
    return mapped.reindex(eligible_tickers, fill_value=0.0).fillna(0.0).astype(np.float64)


def _compute_signal_and_nli_rates(
    nli_df: pd.DataFrame | None,
    eligible_pairs: list[tuple[str, str]],
    tau: float | None,
) -> tuple[float, float, float, float]:
    if nli_df is None or not eligible_pairs:
        return 0.0, float("nan"), float("nan"), float("nan")

    pairs_df = pd.DataFrame(eligible_pairs, columns=["rebalance_date", "ticker"])
    merged = pairs_df.merge(
        nli_df[["rebalance_date", "ticker", "raw_score", "p_entail", "nli_label"]],
        on=["rebalance_date", "ticker"],
        how="left",
    )
    labels = merged["nli_label"].fillna("neutral").astype(str).str.strip().str.lower()
    p_entail = pd.to_numeric(merged["p_entail"], errors="coerce").fillna(0.0)
    raw_scores = pd.to_numeric(merged["raw_score"], errors="coerce").fillna(0.0)

    neutral_rate = float((labels == "neutral").mean())
    contradiction_rate = float((labels == "contradiction").mean())

    if tau is not None:
        passed = (labels == "entailment") & (p_entail >= float(tau))
        pass_rate = float(passed.mean())
        effective_scores = np.where(passed.to_numpy(), raw_scores.to_numpy(dtype=np.float64), 0.0)
    else:
        pass_rate = float((labels == "entailment").mean())
        effective_scores = raw_scores.to_numpy(dtype=np.float64)

    signal_coverage = float((np.abs(effective_scores) > 0.0).mean())
    return signal_coverage, pass_rate, neutral_rate, contradiction_rate


def _compute_regime_metrics(
    returns_slice: pd.Series,
    arm: str,
    cost_bps: float,
    tau: float,
    regime: str,
) -> dict[str, Any]:
    n_days = len(returns_slice)
    if n_days == 0:
        return {
            "arm": arm,
            "cost_bps": float(cost_bps),
            "tau": tau,
            "regime": regime,
            "n_days": 0,
            "start_date": "",
            "end_date": "",
            "sharpe_ratio": 0.0,
            "lo_se_iid": 0.0,
            "lo_se_hac": 0.0,
            "net_annualized_return": 0.0,
            "net_cumulative_return": 0.0,
            "max_drawdown": 0.0,
        }

    lo = lo_sharpe_se(returns_slice, periods_per_year=252)
    wealth_end = float((1.0 + returns_slice).prod())
    net_cum_ret = wealth_end - 1.0
    net_ann_ret = -1.0 if wealth_end <= 0.0 else float(wealth_end ** (252.0 / n_days) - 1.0)
    wealth_curve = (1.0 + returns_slice).cumprod()
    running_peak = wealth_curve.cummax().clip(lower=1.0)
    max_dd = float((wealth_curve / running_peak - 1.0).min())

    return {
        "arm": arm,
        "cost_bps": float(cost_bps),
        "tau": tau,
        "regime": regime,
        "n_days": int(n_days),
        "start_date": str(returns_slice.index[0]),
        "end_date": str(returns_slice.index[-1]),
        "sharpe_ratio": float(lo.sharpe_annual),
        "lo_se_iid": float(lo.se_iid_annual),
        "lo_se_hac": float(lo.se_hac_annual),
        "net_annualized_return": float(net_ann_ret),
        "net_cumulative_return": float(net_cum_ret),
        "max_drawdown": float(max_dd),
    }


def _compute_paired_rq3_block(
    paired_df: pd.DataFrame,
    tau_grid: tuple[float, ...],
) -> dict[str, Any]:
    n_paired = len(paired_df)
    if n_paired == 0:
        return {
            "n_paired": 0,
            "no_retrieval_failure_count": 0,
            "no_retrieval_failure_rate": 0.0,
            "no_retrieval_entailment_rate": 0.0,
            "no_retrieval_neutral_rate": 0.0,
            "no_retrieval_contradiction_rate": 0.0,
            "rag_failure_count": 0,
            "rag_failure_rate": 0.0,
            "rag_entailment_rate": 0.0,
            "rag_neutral_rate": 0.0,
            "rag_contradiction_rate": 0.0,
            "mcnemar": {
                "n00": 0,
                "n01": 0,
                "n10": 0,
                "n11": 0,
                "statistic": 0.0,
                "p_value": 1.0,
                "exact": True,
            },
            "two_proportion_z": {
                "p_a": 0.0,
                "p_b": 0.0,
                "diff": 0.0,
                "z_stat": 0.0,
                "p_value": 1.0,
                "n_a": 0,
                "n_b": 0,
            },
            "per_tau": {},
        }

    lbl_a = paired_df["nli_label_no_retrieval"]
    lbl_b = paired_df["nli_label_rag"]
    p_a_ent = paired_df["p_entail_no_retrieval"]
    p_b_ent = paired_df["p_entail_rag"]

    a_failed = (lbl_a != "entailment").to_numpy(dtype=bool)
    b_failed = (lbl_b != "entailment").to_numpy(dtype=bool)

    mc = mcnemar_test(a_failed, b_failed)
    z_res = two_proportion_z_test(int(a_failed.sum()), n_paired, int(b_failed.sum()), n_paired)

    per_tau: dict[str, dict[str, Any]] = {}
    for tau in tau_grid:
        a_pass = (lbl_a == "entailment") & (p_a_ent >= float(tau))
        b_pass = (lbl_b == "entailment") & (p_b_ent >= float(tau))
        a_tau_fail = (~a_pass).to_numpy(dtype=bool)
        b_tau_fail = (~b_pass).to_numpy(dtype=bool)
        tau_mc = mcnemar_test(a_tau_fail, b_tau_fail)
        tau_z = two_proportion_z_test(
            int(a_tau_fail.sum()), n_paired, int(b_tau_fail.sum()), n_paired
        )
        per_tau[f"{tau:.2f}"] = {
            "tau": float(tau),
            "no_retrieval_pass_rate": float(a_pass.mean()),
            "no_retrieval_failure_rate": float(a_tau_fail.mean()),
            "rag_pass_rate": float(b_pass.mean()),
            "rag_failure_rate": float(b_tau_fail.mean()),
            "mcnemar_p_value": float(tau_mc.p_value),
            "z_p_value": float(tau_z.p_value),
        }

    return {
        "n_paired": int(n_paired),
        "no_retrieval_failure_count": int(a_failed.sum()),
        "no_retrieval_failure_rate": float(a_failed.mean()),
        "no_retrieval_entailment_rate": float((lbl_a == "entailment").mean()),
        "no_retrieval_neutral_rate": float((lbl_a == "neutral").mean()),
        "no_retrieval_contradiction_rate": float((lbl_a == "contradiction").mean()),
        "rag_failure_count": int(b_failed.sum()),
        "rag_failure_rate": float(b_failed.mean()),
        "rag_entailment_rate": float((lbl_b == "entailment").mean()),
        "rag_neutral_rate": float((lbl_b == "neutral").mean()),
        "rag_contradiction_rate": float((lbl_b == "contradiction").mean()),
        "mcnemar": {
            "n00": mc.n00,
            "n01": mc.n01,
            "n10": mc.n10,
            "n11": mc.n11,
            "statistic": mc.statistic,
            "p_value": mc.p_value,
            "exact": mc.exact,
        },
        "two_proportion_z": {
            "p_a": z_res.p_a,
            "p_b": z_res.p_b,
            "diff": z_res.diff,
            "z_stat": z_res.z_stat,
            "p_value": z_res.p_value,
            "n_a": z_res.n_a,
            "n_b": z_res.n_b,
        },
        "per_tau": per_tau,
    }


def _compute_rq3_comparison(
    no_ret_df: pd.DataFrame,
    rag_df: pd.DataFrame,
    tau_grid: tuple[float, ...],
    cutoff_iso: str,
) -> dict[str, Any]:
    paired = no_ret_df.merge(
        rag_df,
        on=["rebalance_date", "ticker"],
        how="inner",
        suffixes=("_no_retrieval", "_rag"),
    ).sort_values(["rebalance_date", "ticker"], kind="mergesort")

    overall = _compute_paired_rq3_block(paired, tau_grid)
    pre_df = paired[paired["rebalance_date"] <= cutoff_iso]
    post_df = paired[paired["rebalance_date"] > cutoff_iso]
    overall["cutoff_date"] = cutoff_iso
    overall["by_regime"] = {
        "pre_cutoff": _compute_paired_rq3_block(pre_df, tau_grid),
        "post_cutoff": _compute_paired_rq3_block(post_df, tau_grid),
    }
    overall["survivorship_caveat"] = SURVIVORSHIP_CAVEAT
    return overall


def run_ablation_pipeline(
    prices_df: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    schedule: list[RebalancePoint],
    no_retrieval_nli_df: pd.DataFrame,
    rag_nli_df: pd.DataFrame,
    config: ExperimentConfig | None = None,
    cost_bps_list: tuple[float, ...] = (10.0, 20.0),
    n_boot: int = 2000,
    output_dir: Path | None = None,
) -> AblationOutputs:
    if not schedule:
        raise ValueError("schedule must not be empty.")
    if not cost_bps_list:
        raise ValueError("cost_bps_list must not be empty.")

    cfg = config or ExperimentConfig()
    sorted_schedule = sorted(schedule, key=lambda rp: rp.rebalance_date)
    cutoff_iso = cfg.llm_cutoff_date.isoformat()

    fund = fundamentals_df.copy()
    fund["rebalance_date"] = fund["rebalance_date"].map(_normalize_date_str)
    no_ret = _prepare_nli_frame(no_retrieval_nli_df)
    rag = _prepare_nli_frame(rag_nli_df)

    weights_by_arm: dict[str, dict[str, pd.Series]] = {
        "equal_weight": {},
        "quant_only": {},
        "quant_llm_no_retrieval": {},
        "quant_rag_ungated": {},
    }
    for tau in cfg.tau_grid:
        weights_by_arm[f"quant_rag_nli_tau_{tau:.2f}"] = {}

    eligible_pairs: list[tuple[str, str]] = []
    for rp in sorted_schedule:
        r_date_iso = rp.rebalance_date.isoformat()
        fund_slice = fund[fund["rebalance_date"] == r_date_iso]
        if fund_slice.empty:
            raise ValueError(f"No fundamentals rows found for rebalance_date={r_date_iso}.")

        w_quant = compute_quant_weights(fund_slice)
        eligible_idx = w_quant.index
        for ticker in eligible_idx:
            eligible_pairs.append((r_date_iso, str(ticker)))

        # Compute 1/N over the exact eligible ticker index used by Quant-Only.
        weights_by_arm["equal_weight"][r_date_iso] = compute_equal_weights(list(eligible_idx))
        weights_by_arm["quant_only"][r_date_iso] = w_quant

        no_ret_scores = _build_date_score_series(no_ret, r_date_iso, eligible_idx, tau=None)
        weights_by_arm["quant_llm_no_retrieval"][r_date_iso] = apply_multiplicative_tilt(
            w_quant, no_ret_scores, alpha=cfg.alpha_tilt
        )

        rag_scores = _build_date_score_series(rag, r_date_iso, eligible_idx, tau=None)
        weights_by_arm["quant_rag_ungated"][r_date_iso] = apply_multiplicative_tilt(
            w_quant, rag_scores, alpha=cfg.alpha_tilt
        )

        for tau in cfg.tau_grid:
            gated_scores = _build_date_score_series(rag, r_date_iso, eligible_idx, tau=tau)
            weights_by_arm[f"quant_rag_nli_tau_{tau:.2f}"][r_date_iso] = apply_multiplicative_tilt(
                w_quant, gated_scores, alpha=cfg.alpha_tilt
            )

    arm_specs: list[tuple[str, float, pd.DataFrame | None, float | None]] = [
        ("equal_weight", float("nan"), None, None),
        ("quant_only", float("nan"), None, None),
        ("quant_llm_no_retrieval", float("nan"), no_ret, None),
        ("quant_rag_ungated", float("nan"), rag, None),
    ]
    for tau in cfg.tau_grid:
        arm_specs.append((f"quant_rag_nli_tau_{tau:.2f}", float(tau), rag, float(tau)))

    signal_metrics_by_arm: dict[str, tuple[float, float, float, float]] = {
        arm: _compute_signal_and_nli_rates(nli_src, eligible_pairs, tau_val)
        for arm, _, nli_src, tau_val in arm_specs
    }

    summary_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    arm_returns: dict[str, pd.Series] = {}

    for cost_bps in cost_bps_list:
        bt_by_arm: dict[str, BacktestResult] = {}
        for arm, _, _, _ in arm_specs:
            bt = run_backtest(
                prices_df=prices_df,
                target_weights_by_date=weights_by_arm[arm],
                cost_bps=float(cost_bps),
                rf_annual=0.0,
            )
            bt_by_arm[arm] = bt
            arm_returns[f"{arm}@{float(cost_bps):g}bps"] = bt.daily_returns

        n_trials = len(arm_specs)
        annual_sharpes = [bt_by_arm[arm].sharpe_ratio for arm, _, _, _ in arm_specs]
        var_sharpe_trials = float(np.var(annual_sharpes, ddof=1)) if n_trials > 1 else 0.0

        quant_ret = bt_by_arm["quant_only"].daily_returns
        rag_ungated_ret = bt_by_arm["quant_rag_ungated"].daily_returns

        for arm, tau_val, _, _ in arm_specs:
            bt = bt_by_arm[arm]
            lo = lo_sharpe_se(bt.daily_returns, periods_per_year=252)
            dsr_res = deflated_sharpe_ratio(
                bt.daily_returns,
                n_trials=n_trials,
                var_sharpe_trials=var_sharpe_trials,
                periods_per_year=252,
            )
            lw_quant = ledoit_wolf_sharpe_diff(
                bt.daily_returns,
                quant_ret,
                n_boot=n_boot,
                periods_per_year=252,
                seed=cfg.llm_seed,
            )
            lw_rag = ledoit_wolf_sharpe_diff(
                bt.daily_returns,
                rag_ungated_ret,
                n_boot=n_boot,
                periods_per_year=252,
                seed=cfg.llm_seed,
            )
            sig_cov, nli_pass, nli_neut, nli_contr = signal_metrics_by_arm[arm]

            summary_rows.append(
                {
                    "arm": arm,
                    "cost_bps": float(cost_bps),
                    "tau": tau_val,
                    "sharpe_ratio": float(bt.sharpe_ratio),
                    "lo_se_iid": float(lo.se_iid_annual),
                    "lo_se_hac": float(lo.se_hac_annual),
                    "max_drawdown": float(bt.max_drawdown),
                    "mean_one_way_turnover": float(bt.mean_one_way_turnover),
                    "annualized_turnover": float(bt.annualized_turnover),
                    "net_annualized_return": float(bt.net_annualized_return),
                    "net_cumulative_return": float(bt.net_cumulative_return),
                    "annualized_volatility": float(bt.annualized_volatility),
                    "total_cost_drag": float(bt.total_cost_drag),
                    "signal_coverage": float(sig_cov),
                    "nli_pass_rate": float(nli_pass),
                    "nli_neutral_rate": float(nli_neut),
                    "nli_contradiction_rate": float(nli_contr),
                    "dsr": float(dsr_res.dsr),
                    "dsr_benchmark_sharpe": float(dsr_res.sharpe_benchmark_annual),
                    "dsr_n_trials": int(dsr_res.n_trials),
                    "lw_sharpe_diff_vs_quant": float(lw_quant.sharpe_diff),
                    "lw_pvalue_vs_quant": float(lw_quant.p_value),
                    "lw_sharpe_diff_vs_rag_ungated": float(lw_rag.sharpe_diff),
                    "lw_pvalue_vs_rag_ungated": float(lw_rag.p_value),
                }
            )

            pre_slice = bt.daily_returns[bt.daily_returns.index <= cutoff_iso]
            post_slice = bt.daily_returns[bt.daily_returns.index > cutoff_iso]
            regime_rows.append(
                _compute_regime_metrics(pre_slice, arm, float(cost_bps), tau_val, "pre_cutoff")
            )
            regime_rows.append(
                _compute_regime_metrics(post_slice, arm, float(cost_bps), tau_val, "post_cutoff")
            )

    ablation_summary = pd.DataFrame(summary_rows)
    regime_split_summary = pd.DataFrame(regime_rows)
    rq3_comparison = _compute_rq3_comparison(no_ret, rag, cfg.tau_grid, cutoff_iso)

    if output_dir is not None:
        out_dir = Path(output_dir)
        _atomic_write_df_csv(ablation_summary, out_dir / "ablation_summary.csv")
        _atomic_write_df_parquet(ablation_summary, out_dir / "ablation_summary.parquet")
        _atomic_write_df_csv(regime_split_summary, out_dir / "regime_split_summary.csv")
        _atomic_write_json(rq3_comparison, out_dir / "rq3_hallucination_comparison.json")

    return AblationOutputs(
        ablation_summary=ablation_summary,
        regime_split_summary=regime_split_summary,
        rq3_comparison=rq3_comparison,
        arm_returns=arm_returns,
    )


def _load_first_existing_parquet(candidates: list[Path], label: str) -> pd.DataFrame:
    for path in candidates:
        if path.exists():
            return pd.read_parquet(path)
    joined = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {label} file; checked: {joined}")


def _load_nli_inputs(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined_parquet = artifacts_dir / "nli_verification.parquet"
    if combined_parquet.exists():
        df = pd.read_parquet(combined_parquet)
        return (
            df[df["mode"] == "no_retrieval"].copy(),
            df[df["mode"] == "rag"].copy(),
        )

    no_ret_pq = artifacts_dir / "nli_no_retrieval.parquet"
    rag_pq = artifacts_dir / "nli_rag.parquet"
    if no_ret_pq.exists() and rag_pq.exists():
        return pd.read_parquet(no_ret_pq), pd.read_parquet(rag_pq)

    for jsonl_name in ("nli_verification.jsonl", "nli_cache.jsonl"):
        jsonl_path = artifacts_dir / jsonl_name
        if jsonl_path.exists():
            rows: list[dict[str, Any]] = []
            lines = [ln.strip() for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for idx, ln in enumerate(lines):
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    if idx == len(lines) - 1:
                        continue
                    raise
            df = pd.DataFrame(rows)
            if not df.empty and "mode" in df.columns:
                return (
                    df[df["mode"] == "no_retrieval"].copy(),
                    df[df["mode"] == "rag"].copy(),
                )

    raise FileNotFoundError(
        f"Could not locate NLI verification artifacts under {artifacts_dir}."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Experiment 01 4-arm ablation, tau sweep, and statistical tests."
    )
    parser.add_argument(
        "--universe",
        default="us_large50",
        choices=["us_large50", "dow30"],
        help="Universe preset name.",
    )
    parser.add_argument("--start-quarter", default="2022Q1", help="Start quarter (YYYYQ[1-4]).")
    parser.add_argument("--end-quarter", default="2025Q4", help="End quarter (YYYYQ[1-4]).")
    parser.add_argument("--data-dir", default="data", help="Directory containing prices and fundamentals.")
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/01_hallucination_nli",
        help="Directory containing NLI inputs and receiving ablation outputs.",
    )
    parser.add_argument("--n-boot", type=int, default=2000, help="Ledoit-Wolf bootstrap draws.")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)
    cfg = ExperimentConfig(
        universe_preset=args.universe,
        start_quarter=args.start_quarter,
        end_quarter=args.end_quarter,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
    )

    universe = get_universe(args.universe)
    universe_tickers = {stock.ticker for stock in universe}

    prices_df = _load_first_existing_parquet(
        [data_dir / "daily_prices.parquet", data_dir / "prices.parquet"],
        label="daily prices",
    )
    fundamentals_df = _load_first_existing_parquet(
        [data_dir / "pit_fundamentals.parquet"],
        label="PIT fundamentals",
    )
    no_ret_df, rag_df = _load_nli_inputs(artifacts_dir)

    prices_df = prices_df[prices_df["ticker"].isin(universe_tickers)].copy()
    fundamentals_df = fundamentals_df[fundamentals_df["ticker"].isin(universe_tickers)].copy()
    if not no_ret_df.empty:
        no_ret_df = no_ret_df[no_ret_df["ticker"].isin(universe_tickers)].copy()
    if not rag_df.empty:
        rag_df = rag_df[rag_df["ticker"].isin(universe_tickers)].copy()

    schedule = build_rebalance_schedule(
        trading_dates=prices_df["date"].unique().tolist(),
        start_quarter=args.start_quarter,
        end_quarter=args.end_quarter,
        cutoff_date=LLM_CUTOFF_DATE,
    )

    outputs = run_ablation_pipeline(
        prices_df=prices_df,
        fundamentals_df=fundamentals_df,
        schedule=schedule,
        no_retrieval_nli_df=no_ret_df,
        rag_nli_df=rag_df,
        config=cfg,
        cost_bps_list=(cfg.default_cost_bps, cfg.robustness_cost_bps),
        n_boot=args.n_boot,
        output_dir=artifacts_dir,
    )

    cols = [
        "arm",
        "cost_bps",
        "sharpe_ratio",
        "lo_se_hac",
        "net_annualized_return",
        "max_drawdown",
        "mean_one_way_turnover",
        "dsr",
        "lw_pvalue_vs_quant",
    ]
    print(outputs.ablation_summary[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
