from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


@dataclass(frozen=True)
class LoSharpeResult:
    sharpe_annual: float
    sharpe_period: float
    se_iid_annual: float
    se_hac_annual: float
    n_obs: int
    max_lag: int


@dataclass(frozen=True)
class SharpeDiffResult:
    sharpe_a: float
    sharpe_b: float
    sharpe_diff: float
    p_value: float
    se_diff: float
    n_boot: int
    block_len: int


@dataclass(frozen=True)
class DSRResult:
    dsr: float
    sharpe_annual: float
    sharpe_benchmark_annual: float
    skewness: float
    kurtosis_pearson: float
    n_trials: int
    n_obs: int


@dataclass(frozen=True)
class McNemarResult:
    n00: int
    n01: int
    n10: int
    n11: int
    statistic: float
    p_value: float
    exact: bool


@dataclass(frozen=True)
class TwoProportionZResult:
    p_a: float
    p_b: float
    diff: float
    z_stat: float
    p_value: float
    n_a: int
    n_b: int


def _to_finite_array(values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def _default_nw_lag(n_obs: int) -> int:
    if n_obs <= 1:
        return 0
    lag = max(1, int(4 * (n_obs / 100.0) ** (2.0 / 9.0)))
    return min(lag, n_obs - 1)


def _newey_west_cov(moments: np.ndarray, max_lag: int) -> np.ndarray:
    n_obs = moments.shape[0]
    centered = moments - moments.mean(axis=0, keepdims=True)
    omega = (centered.T @ centered) / float(n_obs)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / float(max_lag + 1)
        gamma = (centered[lag:].T @ centered[:-lag]) / float(n_obs)
        omega = omega + weight * (gamma + gamma.T)
    return omega


def _sharpe_diff_hac_se(
    r_a: np.ndarray,
    r_b: np.ndarray,
    periods_per_year: int,
    max_lag: int,
) -> tuple[float, float, float]:
    n_obs = len(r_a)
    mu_a = float(np.mean(r_a))
    mu_b = float(np.mean(r_b))
    std_a = float(np.std(r_a, ddof=1))
    std_b = float(np.std(r_b, ddof=1))

    q_sqrt = float(np.sqrt(periods_per_year))
    sr_a = q_sqrt * (mu_a / std_a) if std_a > 1e-12 else 0.0
    sr_b = q_sqrt * (mu_b / std_b) if std_b > 1e-12 else 0.0

    if std_a <= 1e-12 or std_b <= 1e-12:
        return sr_a, sr_b, 0.0

    da = r_a - mu_a
    db = r_b - mu_b
    var_a = std_a * std_a
    var_b = std_b * std_b
    moments = np.column_stack((da, da * da - var_a, db, db * db - var_b))
    omega = _newey_west_cov(moments, max_lag)

    grad = np.array(
        [
            1.0 / std_a,
            -mu_a / (2.0 * std_a ** 3),
            -1.0 / std_b,
            mu_b / (2.0 * std_b ** 3),
        ],
        dtype=np.float64,
    )
    quad = max(float(grad @ omega @ grad), 0.0)
    se_diff = float(np.sqrt(periods_per_year * quad / float(n_obs)))
    return sr_a, sr_b, se_diff


def lo_sharpe_se(
    returns: Sequence[float] | np.ndarray | pd.Series,
    periods_per_year: int = 252,
    max_lag: int | None = None,
) -> LoSharpeResult:
    arr = _to_finite_array(returns)
    n_obs = len(arr)
    lag = _default_nw_lag(n_obs) if max_lag is None else min(max(int(max_lag), 0), max(n_obs - 1, 0))

    if n_obs < 2:
        return LoSharpeResult(
            sharpe_annual=0.0,
            sharpe_period=0.0,
            se_iid_annual=0.0,
            se_hac_annual=0.0,
            n_obs=n_obs,
            max_lag=lag,
        )

    mu = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12 or not np.isfinite(std):
        return LoSharpeResult(
            sharpe_annual=0.0,
            sharpe_period=0.0,
            se_iid_annual=0.0,
            se_hac_annual=0.0,
            n_obs=n_obs,
            max_lag=lag,
        )

    q_sqrt = float(np.sqrt(periods_per_year))
    sr_p = mu / std
    sr_ann = q_sqrt * sr_p
    se_iid_ann = float(np.sqrt((1.0 + 0.5 * sr_p * sr_p) / float(n_obs)) * q_sqrt)

    centered = arr - mu
    var = std * std
    moments = np.column_stack((centered, centered * centered - var))
    omega = _newey_west_cov(moments, lag)
    grad = np.array([1.0 / std, -mu / (2.0 * std ** 3)], dtype=np.float64)
    quad = max(float(grad @ omega @ grad), 0.0)
    se_hac_ann = float(q_sqrt * np.sqrt(quad / float(n_obs)))

    return LoSharpeResult(
        sharpe_annual=sr_ann,
        sharpe_period=sr_p,
        se_iid_annual=se_iid_ann,
        se_hac_annual=se_hac_ann,
        n_obs=n_obs,
        max_lag=lag,
    )


def ledoit_wolf_sharpe_diff(
    returns_a: Sequence[float] | np.ndarray | pd.Series,
    returns_b: Sequence[float] | np.ndarray | pd.Series,
    n_boot: int = 2000,
    block_len: int | None = None,
    periods_per_year: int = 252,
    seed: int = 42,
) -> SharpeDiffResult:
    raw_a = np.asarray(returns_a, dtype=np.float64).ravel()
    raw_b = np.asarray(returns_b, dtype=np.float64).ravel()
    if len(raw_a) != len(raw_b):
        raise ValueError("returns_a and returns_b must have equal length.")

    valid = np.isfinite(raw_a) & np.isfinite(raw_b)
    r_a = raw_a[valid]
    r_b = raw_b[valid]
    n_obs = len(r_a)
    eff_block_len = (
        max(2, int(round(n_obs ** (1.0 / 3.0)))) if block_len is None else max(1, int(block_len))
    )
    if n_obs > 0:
        eff_block_len = min(eff_block_len, n_obs)

    if n_obs < 2:
        return SharpeDiffResult(
            sharpe_a=0.0,
            sharpe_b=0.0,
            sharpe_diff=0.0,
            p_value=1.0,
            se_diff=0.0,
            n_boot=n_boot,
            block_len=eff_block_len,
        )

    if np.allclose(r_a, r_b, atol=1e-15):
        mu_a = float(np.mean(r_a))
        std_a = float(np.std(r_a, ddof=1))
        sr = float(np.sqrt(periods_per_year) * (mu_a / std_a)) if std_a > 1e-12 else 0.0
        return SharpeDiffResult(
            sharpe_a=sr,
            sharpe_b=sr,
            sharpe_diff=0.0,
            p_value=1.0,
            se_diff=0.0,
            n_boot=n_boot,
            block_len=eff_block_len,
        )

    lag = _default_nw_lag(n_obs)
    sr_a, sr_b, se_diff = _sharpe_diff_hac_se(r_a, r_b, periods_per_year, lag)
    sharpe_diff = sr_a - sr_b

    if sharpe_diff == 0.0 and se_diff <= 1e-12:
        return SharpeDiffResult(
            sharpe_a=sr_a,
            sharpe_b=sr_b,
            sharpe_diff=0.0,
            p_value=1.0,
            se_diff=0.0,
            n_boot=n_boot,
            block_len=eff_block_len,
        )

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_obs / float(eff_block_len)))
    offsets = np.arange(eff_block_len, dtype=np.int64)[None, :]
    q_sqrt = float(np.sqrt(periods_per_year))

    use_studentized = se_diff > 1e-12
    z_obs = abs(sharpe_diff) / se_diff if use_studentized else abs(sharpe_diff)

    exceed_count = 0
    valid_boot = 0
    for _ in range(n_boot):
        starts = rng.integers(0, n_obs, size=n_blocks)
        idx = ((starts[:, None] + offsets) % n_obs).ravel()[:n_obs]
        boot_a = r_a[idx]
        boot_b = r_b[idx]

        std_ba = float(np.std(boot_a, ddof=1))
        std_bb = float(np.std(boot_b, ddof=1))
        if std_ba <= 1e-12 or std_bb <= 1e-12:
            continue

        if use_studentized:
            sr_ba, sr_bb, se_boot = _sharpe_diff_hac_se(boot_a, boot_b, periods_per_year, lag)
            if se_boot <= 1e-12:
                continue
            z_boot = abs((sr_ba - sr_bb) - sharpe_diff) / se_boot
        else:
            sr_ba = q_sqrt * (float(np.mean(boot_a)) / std_ba)
            sr_bb = q_sqrt * (float(np.mean(boot_b)) / std_bb)
            z_boot = abs((sr_ba - sr_bb) - sharpe_diff)

        valid_boot += 1
        if z_boot >= z_obs:
            exceed_count += 1

    p_value = float((1 + exceed_count) / float(valid_boot + 1)) if valid_boot > 0 else 1.0

    return SharpeDiffResult(
        sharpe_a=sr_a,
        sharpe_b=sr_b,
        sharpe_diff=sharpe_diff,
        p_value=p_value,
        se_diff=se_diff,
        n_boot=n_boot,
        block_len=eff_block_len,
    )


def deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray | pd.Series,
    n_trials: int,
    var_sharpe_trials: float | None = None,
    periods_per_year: int = 252,
) -> DSRResult:
    arr = _to_finite_array(returns)
    n_obs = len(arr)

    if n_obs < 3:
        return DSRResult(
            dsr=0.5,
            sharpe_annual=0.0,
            sharpe_benchmark_annual=0.0,
            skewness=0.0,
            kurtosis_pearson=3.0,
            n_trials=n_trials,
            n_obs=n_obs,
        )

    mu = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12 or not np.isfinite(std):
        return DSRResult(
            dsr=0.5,
            sharpe_annual=0.0,
            sharpe_benchmark_annual=0.0,
            skewness=0.0,
            kurtosis_pearson=3.0,
            n_trials=n_trials,
            n_obs=n_obs,
        )

    q_sqrt = float(np.sqrt(periods_per_year))
    sr_p = mu / std
    sr_ann = q_sqrt * sr_p

    skew = float(scipy_stats.skew(arr))
    kurt = float(scipy_stats.kurtosis(arr, fisher=False))
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt):
        kurt = 3.0

    if n_trials > 1:
        if var_sharpe_trials is None:
            var_trials_p = 1.0 / float(max(n_obs - 1, 1))
        else:
            # Convert annualized cross-trial Sharpe variance to period scale.
            var_trials_p = max(float(var_sharpe_trials), 0.0) / float(periods_per_year)
        euler_gamma = float(np.euler_gamma)
        z1 = float(scipy_stats.norm.ppf(1.0 - 1.0 / float(n_trials)))
        z2 = float(scipy_stats.norm.ppf(1.0 - 1.0 / (float(n_trials) * float(np.e))))
        sr_0_p = float(np.sqrt(var_trials_p) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2))
    else:
        sr_0_p = 0.0

    sr_0_ann = q_sqrt * sr_0_p
    radicand = max((1.0 - skew * sr_p + ((kurt - 1.0) / 4.0) * (sr_p * sr_p)) / float(n_obs - 1), 1e-12)
    sigma_sr = float(np.sqrt(radicand))
    dsr = float(scipy_stats.norm.cdf((sr_p - sr_0_p) / sigma_sr))

    return DSRResult(
        dsr=dsr,
        sharpe_annual=sr_ann,
        sharpe_benchmark_annual=sr_0_ann,
        skewness=skew,
        kurtosis_pearson=kurt,
        n_trials=n_trials,
        n_obs=n_obs,
    )


def mcnemar_test(a_failed: Sequence[bool], b_failed: Sequence[bool]) -> McNemarResult:
    a_arr = np.asarray(a_failed, dtype=bool).ravel()
    b_arr = np.asarray(b_failed, dtype=bool).ravel()
    if len(a_arr) != len(b_arr):
        raise ValueError("a_failed and b_failed must have equal length.")

    n00 = int(np.sum((~a_arr) & (~b_arr)))
    n01 = int(np.sum((~a_arr) & b_arr))
    n10 = int(np.sum(a_arr & (~b_arr)))
    n11 = int(np.sum(a_arr & b_arr))

    discordant = n01 + n10
    if discordant == 0:
        return McNemarResult(
            n00=n00,
            n01=n01,
            n10=n10,
            n11=n11,
            statistic=0.0,
            p_value=1.0,
            exact=True,
        )

    if discordant < 25:
        k_min = min(n01, n10)
        p_val = float(scipy_stats.binomtest(k_min, discordant, 0.5).pvalue)
        return McNemarResult(
            n00=n00,
            n01=n01,
            n10=n10,
            n11=n11,
            statistic=float(k_min),
            p_value=p_val,
            exact=True,
        )

    chi2_stat = float(((abs(n01 - n10) - 1.0) ** 2) / float(discordant))
    p_val = float(scipy_stats.chi2.sf(chi2_stat, df=1))
    return McNemarResult(
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        statistic=chi2_stat,
        p_value=p_val,
        exact=False,
    )


def two_proportion_z_test(
    count_a: int,
    n_a: int,
    count_b: int,
    n_b: int,
) -> TwoProportionZResult:
    if n_a <= 0 or n_b <= 0:
        raise ValueError("n_a and n_b must be strictly positive.")
    if count_a < 0 or count_a > n_a or count_b < 0 or count_b > n_b:
        raise ValueError("Counts must satisfy 0 <= count <= n.")

    p_a = float(count_a) / float(n_a)
    p_b = float(count_b) / float(n_b)
    diff = p_a - p_b
    p_pool = float(count_a + count_b) / float(n_a + n_b)

    if p_pool <= 0.0 or p_pool >= 1.0:
        return TwoProportionZResult(
            p_a=p_a,
            p_b=p_b,
            diff=diff,
            z_stat=0.0,
            p_value=1.0,
            n_a=n_a,
            n_b=n_b,
        )

    se = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / float(n_a) + 1.0 / float(n_b))))
    z_stat = diff / se
    p_value = float(2.0 * scipy_stats.norm.sf(abs(z_stat)))
    return TwoProportionZResult(
        p_a=p_a,
        p_b=p_b,
        diff=diff,
        z_stat=z_stat,
        p_value=p_value,
        n_a=n_a,
        n_b=n_b,
    )
