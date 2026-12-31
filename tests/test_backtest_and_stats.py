from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from shared.backtest import (
    apply_multiplicative_tilt,
    compute_one_way_turnover,
    compute_quant_weights,
    run_backtest,
)
from shared.stats import (
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_diff,
    lo_sharpe_se,
    mcnemar_test,
    two_proportion_z_test,
)


def test_compute_quant_weights_positive_sum_and_single_factor_imputation() -> None:
    cross_section = pd.DataFrame(
        [
            {"ticker": "AAPL", "book_to_market": 0.15, "earnings_to_price": 0.04, "gross_profitability": 0.45},
            {"ticker": "MSFT", "book_to_market": 0.10, "earnings_to_price": 0.03, "gross_profitability": 0.55},
            # Financial firm lacks gross_profitability; value rank is combined with neutral 0.5 quality.
            {"ticker": "JPM", "book_to_market": 0.65, "earnings_to_price": 0.09, "gross_profitability": np.nan},
            # Missing B/M falls back to earnings_to_price.
            {"ticker": "WMT", "book_to_market": np.nan, "earnings_to_price": 0.05, "gross_profitability": 0.30},
        ]
    )
    weights = compute_quant_weights(cross_section)
    assert list(weights.index) == ["AAPL", "MSFT", "JPM", "WMT"]
    assert (weights > 0.0).all()
    assert float(weights.sum()) == pytest.approx(1.0)
    # JPM has top B/M (1.0) + imputed quality (0.5) => composite 0.75, beating WMT (0.75*0.5 + 0.333*0.5).
    assert weights["JPM"] > weights["WMT"]

    all_nan = pd.DataFrame(
        [{"ticker": "BAD", "book_to_market": np.nan, "earnings_to_price": np.nan, "gross_profitability": np.nan}]
    )
    with pytest.raises(ValueError):
        compute_quant_weights(all_nan)


def test_apply_multiplicative_tilt_exact_multipliers_and_normalization() -> None:
    tickers = ["A", "B", "C", "D", "E"]
    w_quant = pd.Series([0.2, 0.2, 0.2, 0.2, 0.2], index=tickers, dtype=np.float64)
    scores = pd.Series([-1.0, -0.5, 0.0, 0.5, 1.0], index=tickers, dtype=np.float64)

    w_tilted = apply_multiplicative_tilt(w_quant, scores, alpha=0.5)
    assert float(w_tilted.sum()) == pytest.approx(1.0)
    assert (w_tilted > 0.0).all()

    # Because sum(w_quant * (1 + 0.5 * s)) == 1.0 for symmetric uniform weights, tilted weights equal 0.2 * multiplier.
    expected_multipliers = np.array([0.50, 0.75, 1.00, 1.25, 1.50])
    observed_multipliers = w_tilted.to_numpy() / w_quant.to_numpy()
    np.testing.assert_allclose(observed_multipliers, expected_multipliers, atol=1e-12)


def test_compute_one_way_turnover_and_backtest_drift_nan_and_costs() -> None:
    w_pre = pd.Series({"A": 0.6, "B": 0.4})
    w_target = pd.Series({"A": 0.2, "B": 0.5, "C": 0.3})
    # 0.5 * (|0.2 - 0.6| + |0.5 - 0.4| + |0.3 - 0.0|) = 0.5 * 0.8 = 0.4
    assert compute_one_way_turnover(w_target, w_pre) == pytest.approx(0.4)

    # 4 trading days: t0=d0 (entry at close), d1 (drift), d2 (NaN in B), d3 (rebalance t1).
    prices_df = pd.DataFrame(
        [
            {"date": "2024-01-02", "ticker": "A", "adj_close": 100.0, "daily_return": np.nan},
            {"date": "2024-01-02", "ticker": "B", "adj_close": 100.0, "daily_return": np.nan},
            {"date": "2024-01-03", "ticker": "A", "adj_close": 110.0, "daily_return": 0.10},
            {"date": "2024-01-03", "ticker": "B", "adj_close": 100.0, "daily_return": 0.00},
            {"date": "2024-01-04", "ticker": "A", "adj_close": 110.0, "daily_return": 0.00},
            {"date": "2024-01-04", "ticker": "B", "adj_close": 100.0, "daily_return": np.nan},
            {"date": "2024-01-05", "ticker": "A", "adj_close": 110.0, "daily_return": 0.00},
            {"date": "2024-01-05", "ticker": "B", "adj_close": 120.0, "daily_return": 0.20},
        ]
    )
    targets = {
        "2024-01-02": pd.Series({"A": 0.5, "B": 0.5}),
        "2024-01-05": pd.Series({"A": 0.5, "B": 0.5}),
    }

    res_10 = run_backtest(prices_df, targets, cost_bps=10.0)
    res_20 = run_backtest(prices_df, targets, cost_bps=20.0)

    # t0 close entry earns 0.0 gross and 0.0 net when charge_initial_turnover=False.
    assert res_10.gross_daily_returns.loc["2024-01-02"] == pytest.approx(0.0)
    assert res_10.daily_returns.loc["2024-01-02"] == pytest.approx(0.0)

    # d1 gross = 0.5*0.10 + 0.5*0.00 = 0.05; drifted weights: A=0.55/1.05, B=0.50/1.05.
    assert res_10.gross_daily_returns.loc["2024-01-03"] == pytest.approx(0.05)
    # d2 has NaN return for B; portfolio return comes solely from finite A (0.0) without NaN poisoning.
    assert np.isfinite(res_10.gross_daily_returns.loc["2024-01-04"])
    assert res_10.gross_daily_returns.loc["2024-01-04"] == pytest.approx(0.0)

    # At d3 (rebalance t1): pre-rebalance weights before d3 return were A=0.55/1.05, B=0.50/1.05.
    w_a_d2 = 0.55 / 1.05
    w_b_d2 = 0.50 / 1.05
    r_d3_gross = w_b_d2 * 0.20
    assert res_10.gross_daily_returns.loc["2024-01-05"] == pytest.approx(r_d3_gross)

    w_a_pre_reb = w_a_d2 / (w_a_d2 + w_b_d2 * 1.20)
    w_b_pre_reb = (w_b_d2 * 1.20) / (w_a_d2 + w_b_d2 * 1.20)
    expected_turnover = 0.5 * (abs(0.5 - w_a_pre_reb) + abs(0.5 - w_b_pre_reb))
    assert res_10.rebalance_turnovers.loc["2024-01-05"] == pytest.approx(expected_turnover)

    drag_diff_day = res_10.daily_returns.loc["2024-01-05"] - res_20.daily_returns.loc["2024-01-05"]
    assert drag_diff_day == pytest.approx(expected_turnover * (10.0 / 10_000.0))
    assert res_20.total_cost_drag == pytest.approx(2.0 * res_10.total_cost_drag, rel=1e-4)

    # Zero-volatility constant prices must produce 0.0 Sharpe without division by zero.
    flat_prices = prices_df.copy()
    flat_prices["daily_return"] = np.where(flat_prices["date"] == "2024-01-02", np.nan, 0.0)
    flat_res = run_backtest(flat_prices, targets, cost_bps=0.0)
    assert flat_res.sharpe_ratio == 0.0


def test_lo_sharpe_se_iid_formula_hac_inflation_and_zero_std() -> None:
    rng = np.random.default_rng(7)
    iid_ret = rng.normal(0.0005, 0.01, size=500)
    res_iid = lo_sharpe_se(iid_ret, periods_per_year=252)

    sr_p = float(np.mean(iid_ret) / np.std(iid_ret, ddof=1))
    expected_se_iid = float(np.sqrt((1.0 + 0.5 * sr_p * sr_p) / len(iid_ret)) * np.sqrt(252.0))
    assert res_iid.se_iid_annual > 0.0
    assert res_iid.se_hac_annual > 0.0
    assert res_iid.se_iid_annual == pytest.approx(expected_se_iid, rel=1e-10)

    # Positive AR(1) autocorrelation inflates HAC standard error relative to IID SE.
    n = 600
    eps = rng.normal(0.0, 0.01, size=n)
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.6 * ar1[t - 1] + eps[t]
    ar1 = ar1 + 0.0004
    res_ar = lo_sharpe_se(ar1, periods_per_year=252)
    assert res_ar.se_hac_annual > res_ar.se_iid_annual

    res_const = lo_sharpe_se(np.full(50, 0.001), periods_per_year=252)
    assert res_const.sharpe_annual == 0.0
    assert res_const.se_iid_annual == 0.0
    assert res_const.se_hac_annual == 0.0


def test_ledoit_wolf_sharpe_diff_identical_and_separated() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(0.0003, 0.01, size=300)

    same = ledoit_wolf_sharpe_diff(base, base, n_boot=300, seed=42)
    assert same.sharpe_diff == 0.0
    assert same.p_value == pytest.approx(1.0)

    high = rng.normal(0.004, 0.008, size=300)
    low = rng.normal(-0.001, 0.012, size=300)
    sep = ledoit_wolf_sharpe_diff(high, low, n_boot=400, seed=42)
    assert sep.sharpe_diff > 0.0
    assert 0.0 < sep.p_value < 0.05


def test_deflated_sharpe_ratio_monotone_pearson_kurtosis_and_scaling() -> None:
    rng = np.random.default_rng(99)
    ret = rng.normal(0.0012, 0.01, size=252)

    dsr_1 = deflated_sharpe_ratio(ret, n_trials=1, var_sharpe_trials=0.25, periods_per_year=252)
    dsr_5 = deflated_sharpe_ratio(ret, n_trials=5, var_sharpe_trials=0.25, periods_per_year=252)
    dsr_20 = deflated_sharpe_ratio(ret, n_trials=20, var_sharpe_trials=0.25, periods_per_year=252)

    assert dsr_1.dsr > dsr_5.dsr > dsr_20.dsr
    # Pearson kurtosis for normal returns centers around 3.0 (not Fisher excess 0.0).
    assert 2.2 < dsr_1.kurtosis_pearson < 4.0

    # Verify annualized var_sharpe_trials scales sharpe_benchmark_annual directly via sqrt(var_sharpe_trials).
    n_trials = 10
    var_ann = 0.36
    dsr_scaled = deflated_sharpe_ratio(ret, n_trials=n_trials, var_sharpe_trials=var_ann, periods_per_year=252)
    euler_gamma = float(np.euler_gamma)
    expected_bench = np.sqrt(var_ann) * (
        (1.0 - euler_gamma) * scipy_stats.norm.ppf(1.0 - 1.0 / n_trials)
        + euler_gamma * scipy_stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )
    assert dsr_scaled.sharpe_benchmark_annual == pytest.approx(expected_bench, rel=1e-10)


def test_mcnemar_and_two_proportion_z_test() -> None:
    # Exact binomial branch: n01=2, n10=12 (discordant=14 < 25).
    a_small = [False] * 10 + [False] * 2 + [True] * 12 + [True] * 6
    b_small = [False] * 10 + [True] * 2 + [False] * 12 + [True] * 6
    mc_exact = mcnemar_test(a_small, b_small)
    assert mc_exact.exact is True
    assert mc_exact.n01 == 2
    assert mc_exact.n10 == 12
    assert mc_exact.p_value == pytest.approx(scipy_stats.binomtest(2, 14, 0.5).pvalue)

    # Chi-squared continuity-corrected branch: n01=5, n10=25 (discordant=30 >= 25).
    a_large = [False] * 5 + [True] * 25 + [False] * 10
    b_large = [True] * 5 + [False] * 25 + [False] * 10
    mc_chi2 = mcnemar_test(a_large, b_large)
    assert mc_chi2.exact is False
    expected_chi2 = ((abs(5 - 25) - 1.0) ** 2) / 30.0
    assert mc_chi2.statistic == pytest.approx(expected_chi2)
    assert mc_chi2.p_value == pytest.approx(scipy_stats.chi2.sf(expected_chi2, df=1))

    # Zero-discordant edge case.
    mc_zero = mcnemar_test([True, False, True], [True, False, True])
    assert mc_zero.n01 == 0
    assert mc_zero.n10 == 0
    assert mc_zero.statistic == 0.0
    assert mc_zero.p_value == 1.0

    # Two-proportion z-test analytical verification.
    z_res = two_proportion_z_test(40, 100, 20, 100)
    p_pool = 60.0 / 200.0
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / 100.0 + 1.0 / 100.0))
    expected_z = (0.4 - 0.2) / se
    assert z_res.z_stat == pytest.approx(expected_z)
    assert z_res.p_value == pytest.approx(2.0 * scipy_stats.norm.sf(abs(expected_z)))

    z_edge = two_proportion_z_test(0, 10, 0, 10)
    assert z_edge.z_stat == 0.0
    assert z_edge.p_value == 1.0
