from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from shared import edgar_loader
from shared.config import UniverseStock
from shared.edgar_loader import (
    MIN_REQUEST_INTERVAL_SEC,
    compute_pit_fundamentals_for_date,
    fetch_company_facts,
    fetch_filings_sections,
    get_sec_user_agent,
    normalize_acceptance_datetime,
    parse_filing_sections,
    strip_sec_html,
)
from tests.conftest import MockHTTPResponse


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        ("2024-04-01T16:30:05.123Z", "2024-04-01T16:30:05Z"),
        ("2024-04-01T16:30:05Z", "2024-04-01T16:30:05Z"),
        ("20240401163005", "2024-04-01T16:30:05Z"),
        ("2024-04-01T12:30:05-04:00", "2024-04-01T16:30:05Z"),
    ],
)
def test_normalize_acceptance_datetime_valid(raw_val: str, expected: str) -> None:
    assert normalize_acceptance_datetime(raw_val) == expected


@pytest.mark.parametrize(
    "bad_val",
    [
        "",
        "   ",
        "2024-04-01",
        "not-a-timestamp",
        "20240401",
        None,
        12345,
    ],
)
def test_normalize_acceptance_datetime_rejects_malformed(bad_val: Any) -> None:
    with pytest.raises(ValueError):
        normalize_acceptance_datetime(bad_val)


def test_strip_sec_html_and_parse_10k_skips_toc_stubs() -> None:
    toc_and_body_10k = """
    <html>
      <head><style>.hidden{display:none;}</style><script>alert(1);</script></head>
      <body>
        <ix:header><ix:hidden>999999</ix:hidden></ix:header>
        <p>Table of Contents</p>
        <p>Item 1A. Risk Factors&nbsp;&nbsp;12</p>
        <p>Item 1B. Unresolved Staff Comments&nbsp;&nbsp;20</p>
        <p>Item 7. Management's Discussion and Analysis&nbsp;&nbsp;35</p>
        <p>Item 8. Financial Statements&nbsp;&nbsp;60</p>

        <h2>Item 1A. Risk Factors</h2>
        <p>Supply chain disruptions, semiconductor shortages, and foreign exchange volatility could materially impact operating margins and customer fulfillment timelines across global regions during fiscal year 2024 and beyond. Competitive pricing pressure and regulatory compliance obligations further heighten execution risk.</p>

        <h2>Item 1B. Unresolved Staff Comments</h2>
        <p>None.</p>

        <h2>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</h2>
        <p>Total net sales increased 11 percent year-over-year driven by higher cloud subscription adoption, enterprise license renewals, and disciplined operating expense management across core segments, generating strong free cash flow and expanding gross margin by 180 basis points.</p>

        <h2>Item 8. Financial Statements and Supplementary Data</h2>
        <p>Consolidated balance sheets follow.</p>
      </body>
    </html>
    """
    plain = strip_sec_html(toc_and_body_10k)
    assert "alert(1)" not in plain
    assert "999999" not in plain
    assert "\xa0" not in plain

    sections = parse_filing_sections(plain, "10-K")
    assert set(sections.keys()) == {"item_1a", "item_7"}
    assert "Supply chain disruptions" in sections["item_1a"][1]
    assert "Total net sales increased 11 percent" in sections["item_7"][1]


def test_parse_10q_sections_skips_toc_stubs() -> None:
    html_10q = """
    <html><body>
      <p>Part I, Item 2. Management's Discussion and Analysis ... 4</p>
      <p>Item 3. Quantitative and Qualitative Disclosures ... 12</p>
      <p>Part II, Item 1A. Risk Factors ... 18</p>
      <p>Item 2. Unregistered Sales of Equity Securities ... 22</p>

      <p>Part I, Item 2. Management's Discussion and Analysis of Financial Condition and Results of Operations</p>
      <p>Quarterly revenue rose 9 percent to 14.2 billion dollars on strong recurring services demand, improved product mix, and lower logistics costs, while operating income expanded faster than revenue due to fixed cost leverage across North America and Europe.</p>
      <p>Item 3. Quantitative and Qualitative Disclosures About Market Risk</p>

      <p>Part II, Item 1A. Risk Factors</p>
      <p>Macroeconomic uncertainty, elevated interest rates, and potential cybersecurity incidents could adversely affect enterprise software renewals, customer budgets, and third-party vendor continuity over the remainder of the fiscal year.</p>
      <p>Item 2. Unregistered Sales of Equity Securities and Use of Proceeds</p>
    </body></html>
    """
    plain = strip_sec_html(html_10q)
    sections = parse_filing_sections(plain, "10-Q")
    assert set(sections.keys()) == {"item_1a", "item_7"}
    assert "Quarterly revenue rose 9 percent" in sections["item_7"][1]
    assert "Macroeconomic uncertainty" in sections["item_1a"][1]


def test_parse_10k_item7_ignores_unbounded_toc_and_prose_crossref() -> None:
    filler_risk = "Supply risk and competitive pressure remain elevated across global markets. " * 8
    text = (
        "Table of Contents\n"
        "Item 7. Management's Discussion and Analysis 35\n"
        "Item 9. Changes in Disagreements with Accountants 72\n"
        "\n"
        "Item 1A. Risk Factors\n"
        f"{filler_risk}\n"
        "Item 1B. Unresolved Staff Comments\n"
        "None.\n"
        "Item 5. Market for Registrant's Common Equity\n"
        "Item 7. Management's Discussion and Analysis of this report describes liquidity in detail.\n"
        "\n"
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations\n"
        + ("Actual MD&A body: revenue grew 14 percent with disciplined operating leverage and strong free cash flow. " * 3)
        + "\n\n"
        "Item 8. Financial Statements and Supplementary Data\n"
        "Balance sheet details.\n"
    )
    sections = parse_filing_sections(text, "10-K")
    assert "item_7" in sections
    assert "Actual MD&A body: revenue grew 14 percent" in sections["item_7"][1]
    assert "Supply risk and competitive pressure" not in sections["item_7"][1]
    assert "describes liquidity in detail" not in sections["item_7"][1]


def test_xbrl_hard_pit_filter_and_financial_sector_missing_cogs(
    sample_universe: list[UniverseStock],
    synthetic_company_facts: dict[str, dict[str, Any]],
) -> None:
    pit_prices = pd.Series({"AAPL": 170.0, "MSFT": 420.0, "JPM": 195.0, "WMT": 60.0})

    # AAPL has StockholdersEquity=6.0e10 (filed 2023-11-15) and 6.9e10 (filed 2024-04-02).
    df_apr1 = compute_pit_fundamentals_for_date(
        company_facts_by_cik=synthetic_company_facts,
        rebalance_date=date(2024, 4, 1),
        pit_prices=pit_prices,
        universe=sample_universe,
    )
    aapl_apr1 = df_apr1[df_apr1["ticker"] == "AAPL"].iloc[0]
    assert aapl_apr1["book_equity"] == pytest.approx(6.0e10)
    assert aapl_apr1["latest_fact_filed"] == "2023-11-15"

    df_apr2 = compute_pit_fundamentals_for_date(
        company_facts_by_cik=synthetic_company_facts,
        rebalance_date=date(2024, 4, 2),
        pit_prices=pit_prices,
        universe=sample_universe,
    )
    aapl_apr2 = df_apr2[df_apr2["ticker"] == "AAPL"].iloc[0]
    assert aapl_apr2["book_equity"] == pytest.approx(6.9e10)
    assert aapl_apr2["latest_fact_filed"] == "2024-04-02"

    # Financial-sector stock JPM omits COGS/GrossProfit and must yield NaN without inf or errors.
    jpm_row = df_apr1[df_apr1["ticker"] == "JPM"].iloc[0]
    assert np.isnan(jpm_row["cogs"])
    assert np.isnan(jpm_row["gross_profit"])
    assert np.isnan(jpm_row["gross_profitability"])
    assert np.isfinite(jpm_row["book_to_market"])
    assert np.isfinite(jpm_row["earnings_to_price"])


@pytest.mark.parametrize(
    ("form", "start_s", "end_s", "raw_val", "expected_annualized"),
    [
        ("10-K", "2023-01-01", "2023-12-31", 100.0, 100.0),
        ("10-Q", "2024-01-01", "2024-03-31", 25.0, 100.0),
        ("10-Q", "2024-01-01", "2024-06-30", 50.0, 100.0),
        ("10-Q", "2024-01-01", "2024-09-30", 75.0, 100.0),
        ("10-Q", "2023-01-01", "2023-12-31", 100.0, 100.0),
    ],
)
def test_xbrl_flow_duration_normalization_buckets(
    form: str,
    start_s: str,
    end_s: str,
    raw_val: float,
    expected_annualized: float,
) -> None:
    stock = UniverseStock("TEST", "TEST", "0000000001", "Test Corp", "Technology", False, False)
    facts_by_cik = {
        "0000000001": {
            "facts": {
                "us-gaap": {
                    "NetIncomeLoss": {
                        "units": {
                            "USD": [
                                {
                                    "filed": "2024-03-01",
                                    "start": start_s,
                                    "end": end_s,
                                    "val": raw_val,
                                    "form": form,
                                },
                                # Non-standard 40-day stub filed later must be ignored in favor of valid bucket.
                                {
                                    "filed": "2024-03-15",
                                    "start": "2024-02-01",
                                    "end": "2024-03-12",
                                    "val": 9999.0,
                                    "form": "10-Q",
                                },
                            ]
                        }
                    }
                }
            }
        }
    }
    res = compute_pit_fundamentals_for_date(
        company_facts_by_cik=facts_by_cik,
        rebalance_date=date(2024, 4, 1),
        pit_prices=pd.Series({"TEST": 50.0}),
        universe=[stock],
    )
    assert res["net_income"].iloc[0] == pytest.approx(expected_annualized)


def test_sec_user_agent_rate_limit_and_429_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAGQUAN_SEC_USER_AGENT", "   ")
    with pytest.raises(ValueError):
        get_sec_user_agent()

    monkeypatch.setenv("RAGQUAN_SEC_USER_AGENT", "RAGQUAN-TestSuite qa@example.org")
    assert get_sec_user_agent() == "RAGQUAN-TestSuite qa@example.org"

    # Reset module monotonic tracker so rate limiter waits deterministically on rapid consecutive calls.
    monkeypatch.setattr(edgar_loader, "_LAST_REQUEST_MONOTONIC", None)

    recorded_headers: list[dict[str, str]] = []
    recorded_urls: list[str] = []
    sleep_calls: list[float] = []
    attempts = {"count": 0}

    class MockHTTPClient:
        def get(self, url: str, headers: dict[str, str], timeout: float) -> MockHTTPResponse:
            recorded_urls.append(url)
            recorded_headers.append(dict(headers))
            attempts["count"] += 1
            if attempts["count"] == 1:
                return MockHTTPResponse(
                    status_code=429,
                    headers={"Retry-After": "1.5"},
                )
            return MockHTTPResponse(status_code=200, json_data={"facts": {}})

    client = MockHTTPClient()
    fetch_company_facts(
        cik="0000320193",
        cache_dir=None,
        http_client=client,
        sleep_fn=sleep_calls.append,
    )
    # Second request triggers rate-limiter sleep for interval spacing before HTTP call.
    fetch_company_facts(
        cik="0000789019",
        cache_dir=None,
        http_client=client,
        sleep_fn=sleep_calls.append,
    )

    assert len(recorded_urls) == 3
    assert all(h["User-Agent"] == "RAGQUAN-TestSuite qa@example.org" for h in recorded_headers)
    assert any(s >= 1.5 for s in sleep_calls)
    assert any(0.0 < s <= MIN_REQUEST_INTERVAL_SEC + 1e-6 for s in sleep_calls)

    # Verify fetch_filings_sections excludes /A amendments and malformed acceptanceDateTime.
    stock = UniverseStock("AAPL", "AAPL", "0000320193", "Apple Inc.", "Information Technology", True, False)
    submissions_payload = {
        "filings": {
            "recent": {
                "form": ["10-K/A", "10-K", "10-Q"],
                "accessionNumber": ["0000320193-24-000001", "0000320193-24-000002", "0000320193-24-000003"],
                "filingDate": ["2024-02-01", "2024-02-02", "2024-02-03"],
                "reportDate": ["2023-12-31", "2023-12-31", "2023-12-31"],
                "acceptanceDateTime": ["2024-02-01T16:00:00Z", "2024-02-02T16:30:00Z", ""],
                "primaryDocument": ["a.htm", "b.htm", "c.htm"],
            },
            "files": [],
        }
    }
    valid_html = (
        "<html><body><p>Item 1A. Risk Factors</p>"
        + "<p>"
        + ("Macroeconomic demand risk and component supply constraints affect margins. " * 6)
        + "</p><p>Item 1B. Unresolved Staff Comments</p></body></html>"
    )

    class MockFilingsClient:
        def get(self, url: str, headers: dict[str, str], timeout: float) -> MockHTTPResponse:
            if "submissions/" in url:
                return MockHTTPResponse(status_code=200, json_data=submissions_payload)
            return MockHTTPResponse(status_code=200, text=valid_html)

    df_sections = fetch_filings_sections(
        universe=[stock],
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 31),
        cache_dir=tmp_path / "edgar_cache",
        http_client=MockFilingsClient(),
        sleep_fn=lambda _: None,
    )
    assert len(df_sections) == 1
    assert df_sections.iloc[0]["accession_number"] == "0000320193-24-000002"
    assert df_sections.iloc[0]["acceptance_datetime"] == "2024-02-02T16:30:00Z"
    assert (tmp_path / "edgar_cache" / "filings_sections.parquet").exists()
