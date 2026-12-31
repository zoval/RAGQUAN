from __future__ import annotations

from bisect import bisect_left
from datetime import date, datetime, timedelta
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from shared.config import LLM_CUTOFF_DATE, RebalancePoint, UniverseStock, quarter_range


_PRICE_COLUMNS = ["date", "ticker", "adj_close", "daily_return"]


def _to_date(value: date | datetime | str | Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if hasattr(value, "date") and callable(value.date):
        return value.date()
    return date.fromisoformat(str(value).strip()[:10])


def _extract_close_frame(
    raw: pd.DataFrame,
    yf_tickers: list[str],
    yf_to_canon: dict[str, str],
    canon_tickers: set[str],
) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "ticker", "adj_close"])

    # Support pre-normalized long-form frames from offline mock downloaders.
    lower_cols = {str(c).lower(): c for c in raw.columns}
    if "ticker" in lower_cols and any(k in lower_cols for k in ("adj_close", "adj close", "close")):
        date_col = lower_cols.get("date")
        if date_col is not None:
            dates = pd.Series(raw[date_col]).map(lambda v: _to_date(v).isoformat())
        else:
            dates = pd.Series(raw.index).map(lambda v: _to_date(v).isoformat())
        price_col = (
            lower_cols.get("adj_close")
            or lower_cols.get("adj close")
            or lower_cols.get("close")
        )
        tickers = raw[lower_cols["ticker"]].astype(str).map(
            lambda t: yf_to_canon.get(t, t)
        )
        out = pd.DataFrame(
            {
                "date": dates.to_numpy(),
                "ticker": tickers.to_numpy(),
                "adj_close": pd.to_numeric(raw[price_col], errors="coerce").to_numpy(),
            }
        )
        return out[out["ticker"].isin(canon_tickers)]

    # Normalize yfinance wide MultiIndex or single-ticker DataFrame into long format.
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = {str(v) for v in raw.columns.get_level_values(0)}
        level1 = {str(v) for v in raw.columns.get_level_values(1)}
        price_df: pd.DataFrame | None = None

        if any(f in level0 for f in ("Close", "Adj Close")):
            field = "Close" if "Close" in level0 else "Adj Close"
            price_df = raw[field]
        elif any(f in level1 for f in ("Close", "Adj Close")):
            field = "Close" if "Close" in level1 else "Adj Close"
            price_df = raw.xs(field, axis=1, level=1)

        if price_df is None:
            raise ValueError("Downloaded MultiIndex DataFrame lacks 'Close' or 'Adj Close'.")

        if isinstance(price_df, pd.Series):
            sym = yf_tickers[0] if len(yf_tickers) == 1 else str(price_df.name)
            price_df = price_df.to_frame(name=sym)
    else:
        col = "Close" if "Close" in raw.columns else ("Adj Close" if "Adj Close" in raw.columns else None)
        if col is not None and len(yf_tickers) == 1:
            price_df = raw[[col]].rename(columns={col: yf_tickers[0]})
        else:
            # Handle wide mock frame whose columns are already ticker symbols.
            matching_cols = [c for c in raw.columns if str(c) in yf_to_canon or str(c) in canon_tickers]
            if not matching_cols:
                raise ValueError("Downloaded DataFrame lacks recognizable price or ticker columns.")
            price_df = raw[matching_cols]

    price_df = price_df.copy()
    price_df.index = [_to_date(idx).isoformat() for idx in price_df.index]
    price_df.index.name = "date"
    renamed_cols = {c: yf_to_canon.get(str(c), str(c)) for c in price_df.columns}
    price_df = price_df.rename(columns=renamed_cols)
    keep_cols = [c for c in price_df.columns if c in canon_tickers]
    if not keep_cols:
        return pd.DataFrame(columns=["date", "ticker", "adj_close"])

    melted = price_df[keep_cols].reset_index().melt(
        id_vars=["date"], var_name="ticker", value_name="adj_close"
    )
    melted["adj_close"] = pd.to_numeric(melted["adj_close"], errors="coerce")
    return melted


def fetch_daily_prices(
    universe: list[UniverseStock],
    start_date: date,
    end_date: date,
    downloader: Callable[..., pd.DataFrame] | None = None,
) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
    if not universe:
        return pd.DataFrame(columns=_PRICE_COLUMNS)

    yf_tickers = [stock.yfinance_ticker for stock in universe]
    yf_to_canon = {stock.yfinance_ticker: stock.ticker for stock in universe}
    canon_tickers = {stock.ticker for stock in universe}

    if downloader is not None:
        raw = downloader(yf_tickers, start_date, end_date)
    else:
        import yfinance as yf

        # yfinance treats the end bound as exclusive; advance by one day to include end_date.
        raw = yf.download(
            yf_tickers,
            start=start_date.isoformat(),
            end=(end_date + timedelta(days=1)).isoformat(),
            auto_adjust=True,
            progress=False,
            threads=True,
        )

    long_df = _extract_close_frame(raw, yf_tickers, yf_to_canon, canon_tickers)
    if long_df.empty:
        return pd.DataFrame(columns=_PRICE_COLUMNS)

    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()
    long_df = long_df[
        long_df["adj_close"].notna()
        & (long_df["date"] >= start_iso)
        & (long_df["date"] <= end_iso)
    ].copy()
    if long_df.empty:
        return pd.DataFrame(columns=_PRICE_COLUMNS)

    long_df = long_df.drop_duplicates(subset=["date", "ticker"], keep="last")
    long_df = long_df.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    long_df["adj_close"] = long_df["adj_close"].astype(float)
    long_df["daily_return"] = (
        long_df.groupby("ticker", sort=False)["adj_close"].pct_change().astype(float)
    )
    long_df = long_df.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)
    return long_df[_PRICE_COLUMNS]


def build_rebalance_schedule(
    trading_dates: Sequence[date | str],
    start_quarter: str = "2022Q1",
    end_quarter: str = "2025Q4",
    cutoff_date: date = LLM_CUTOFF_DATE,
) -> list[RebalancePoint]:
    sorted_dates = sorted({_to_date(d) for d in trading_dates})
    schedule: list[RebalancePoint] = []
    for quarter_label, anchor_date in quarter_range(start_quarter, end_quarter):
        idx = bisect_left(sorted_dates, anchor_date)
        if idx >= len(sorted_dates):
            raise ValueError(
                f"No trading date >= {anchor_date.isoformat()} for quarter {quarter_label}."
            )
        rebalance_date = sorted_dates[idx]
        schedule.append(
            RebalancePoint(
                quarter_label=quarter_label,
                anchor_date=anchor_date,
                rebalance_date=rebalance_date,
                rebalance_datetime_utc=f"{rebalance_date.isoformat()}T00:00:00Z",
                is_post_cutoff=rebalance_date > cutoff_date,
            )
        )
    return schedule


def get_pit_close_prices(prices_df: pd.DataFrame, as_of_date: date | str) -> pd.Series:
    if prices_df.empty:
        return pd.Series(dtype="float64", name="adj_close")

    as_of_iso = _to_date(as_of_date).isoformat()
    date_strs = prices_df["date"].map(lambda v: _to_date(v).isoformat())
    adj_vals = pd.to_numeric(prices_df["adj_close"], errors="coerce")
    eligible = prices_df[(date_strs <= as_of_iso) & np.isfinite(adj_vals)].copy()
    if eligible.empty:
        return pd.Series(dtype="float64", name="adj_close")

    eligible["_date_iso"] = date_strs.loc[eligible.index]
    eligible["adj_close"] = adj_vals.loc[eligible.index].astype(float)
    eligible = eligible.sort_values(["ticker", "_date_iso"], kind="mergesort")
    latest = eligible.groupby("ticker", sort=True)["adj_close"].last()
    latest.name = "adj_close"
    return latest
