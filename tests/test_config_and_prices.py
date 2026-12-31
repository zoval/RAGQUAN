from __future__ import annotations

from datetime import date
import re

import numpy as np
import pandas as pd
import pytest

from shared.config import (
    DOW30_TICKERS,
    LLM_CUTOFF_DATE,
    SP100_TOP20_NONDOW_TICKERS,
    SURVIVORSHIP_CAVEAT,
    US_LARGE50,
    get_universe,
    quarter_range,
)
from shared.prices_loader import (
    build_rebalance_schedule,
    fetch_daily_prices,
    get_pit_close_prices,
)


def test_universe_presets_counts_uniqueness_and_ciks() -> None:
    dow30 = get_universe("dow30")
    large50 = get_universe("us_large50")

    assert len(DOW30_TICKERS) == 30
    assert len(SP100_TOP20_NONDOW_TICKERS) == 20
    assert len(dow30) == 30
    assert len(large50) == 50
    assert len(US_LARGE50) == 50

    dow_tickers = {s.ticker for s in dow30}
    nondow_tickers = set(SP100_TOP20_NONDOW_TICKERS)
    assert len(dow_tickers) == 30
    assert len(nondow_tickers) == 20
    assert dow_tickers.isdisjoint(nondow_tickers)

    large50_tickers = [s.ticker for s in large50]
    large50_ciks = [s.cik for s in large50]
    assert len(set(large50_tickers)) == 50
    assert len(set(large50_ciks)) == 50

    dow_ciks = [s.cik for s in dow30]
    assert len(set(dow_ciks)) == 30

    for stock in large50:
        assert re.fullmatch(r"\d{10}", stock.cik), f"Invalid 10-digit CIK for {stock.ticker}: {stock.cik}"
        assert stock.ticker
        assert stock.yfinance_ticker
        assert stock.company_name
        assert stock.sector

    assert isinstance(SURVIVORSHIP_CAVEAT, str)
    assert "survivorship" in SURVIVORSHIP_CAVEAT.lower()

    with pytest.raises(ValueError):
        get_universe("unknown_preset")


def test_quarter_range_16_quarters_and_validation() -> None:
    quarters = quarter_range("2022Q1", "2025Q4")
    assert len(quarters) == 16
    assert quarters[0] == ("2022Q1", date(2022, 1, 1))
    assert quarters[1] == ("2022Q2", date(2022, 4, 1))
    assert quarters[10] == ("2024Q3", date(2024, 7, 1))
    assert quarters[11] == ("2024Q4", date(2024, 10, 1))
    assert quarters[-1] == ("2025Q4", date(2025, 10, 1))

    with pytest.raises(ValueError):
        quarter_range("2025Q1", "2024Q4")
    with pytest.raises(ValueError):
        quarter_range("2022Q5", "2023Q1")


def test_build_rebalance_schedule_weekend_holiday_and_cutoff() -> None:
    # Include weekend/holiday quarter anchors: 2022-01-01 (Sat), 2023-01-01 (Sun + Jan 2 holiday).
    trading_days = [
        date(2022, 1, 3),
        date(2022, 4, 1),
        date(2022, 7, 1),
        date(2022, 10, 3),
        date(2023, 1, 3),
        date(2023, 4, 3),
        date(2023, 7, 3),
        date(2023, 10, 2),
        date(2024, 1, 2),
        date(2024, 4, 1),
        date(2024, 7, 1),
        date(2024, 10, 1),
        date(2025, 1, 2),
        date(2025, 4, 1),
        date(2025, 7, 1),
        date(2025, 10, 1),
    ]
    schedule = build_rebalance_schedule(
        trading_dates=trading_days,
        start_quarter="2022Q1",
        end_quarter="2025Q4",
        cutoff_date=LLM_CUTOFF_DATE,
    )
    assert len(schedule) == 16

    by_label = {rp.quarter_label: rp for rp in schedule}
    assert by_label["2022Q1"].anchor_date == date(2022, 1, 1)
    assert by_label["2022Q1"].rebalance_date == date(2022, 1, 3)
    assert by_label["2022Q1"].rebalance_datetime_utc == "2022-01-03T00:00:00Z"

    assert by_label["2023Q1"].anchor_date == date(2023, 1, 1)
    assert by_label["2023Q1"].rebalance_date == date(2023, 1, 3)
    assert by_label["2023Q1"].rebalance_datetime_utc == "2023-01-03T00:00:00Z"

    assert by_label["2024Q3"].rebalance_date == date(2024, 7, 1)
    assert by_label["2024Q3"].is_post_cutoff is False

    assert by_label["2024Q4"].rebalance_date == date(2024, 10, 1)
    assert by_label["2024Q4"].is_post_cutoff is True

    with pytest.raises(ValueError):
        build_rebalance_schedule(
            trading_dates=[date(2022, 1, 3)],
            start_quarter="2022Q1",
            end_quarter="2022Q2",
        )


def test_get_pit_close_prices_excludes_future_dates() -> None:
    prices_df = pd.DataFrame(
        [
            {"date": "2024-03-28", "ticker": "AAPL", "adj_close": 170.0, "daily_return": np.nan},
            {"date": "2024-04-01", "ticker": "AAPL", "adj_close": 172.5, "daily_return": 0.0147},
            {"date": "2024-04-02", "ticker": "AAPL", "adj_close": 199.9, "daily_return": 0.1588},
            {"date": "2024-03-28", "ticker": "MSFT", "adj_close": 410.0, "daily_return": np.nan},
            {"date": "2024-04-05", "ticker": "MSFT", "adj_close": 450.0, "daily_return": 0.0975},
        ]
    )

    pit_apr1 = get_pit_close_prices(prices_df, date(2024, 4, 1))
    assert pit_apr1["AAPL"] == pytest.approx(172.5)
    assert pit_apr1["MSFT"] == pytest.approx(410.0)

    pit_mar27 = get_pit_close_prices(prices_df, "2024-03-27")
    assert pit_mar27.empty


def test_fetch_daily_prices_offline_mock_downloader() -> None:
    universe = [s for s in get_universe("us_large50") if s.ticker in ("AAPL", "BRK-B")]
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    cols = pd.MultiIndex.from_product([["Close"], ["AAPL", "BRK-B"]])
    wide_mock = pd.DataFrame(
        [[185.0, 360.0], [188.7, 363.6], [186.813, 367.236]],
        index=dates,
        columns=cols,
    )

    def _mock_downloader(yf_tickers: list[str], start_d: date, end_d: date) -> pd.DataFrame:
        assert set(yf_tickers) == {"AAPL", "BRK-B"}
        return wide_mock

    out = fetch_daily_prices(
        universe=universe,
        start_date=date(2024, 1, 2),
        end_date=date(2024, 1, 4),
        downloader=_mock_downloader,
    )
    assert list(out.columns) == ["date", "ticker", "adj_close", "daily_return"]
    assert len(out) == 6
    first_day = out[out["date"] == "2024-01-02"]
    assert first_day["daily_return"].isna().all()
    aapl_day2 = out[(out["date"] == "2024-01-03") & (out["ticker"] == "AAPL")]["daily_return"].iloc[0]
    assert aapl_day2 == pytest.approx(0.02)
