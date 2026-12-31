from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from shared.config import UniverseStock


@pytest.fixture
def sample_universe() -> list[UniverseStock]:
    return [
        UniverseStock("AAPL", "AAPL", "0000320193", "Apple Inc.", "Information Technology", True, False),
        UniverseStock("MSFT", "MSFT", "0000789019", "Microsoft Corp", "Information Technology", True, False),
        UniverseStock("JPM", "JPM", "0000019617", "JPMorgan Chase & Co", "Financials", True, True),
        UniverseStock("WMT", "WMT", "0000104169", "Walmart Inc.", "Consumer Staples", True, False),
    ]


@pytest.fixture
def synthetic_prices_df(sample_universe: list[UniverseStock]) -> pd.DataFrame:
    """Deterministic business-day prices spanning 2024Q1 through 2024Q4 (pre and post cutoff)."""
    bdays = pd.bdate_range("2023-12-28", "2024-12-31")
    rng = np.random.default_rng(12345)
    drifts = {
        "AAPL": 0.0007,
        "MSFT": 0.0005,
        "JPM": 0.0004,
        "WMT": 0.0003,
    }
    vols = {
        "AAPL": 0.012,
        "MSFT": 0.011,
        "JPM": 0.013,
        "WMT": 0.009,
    }

    rows: list[dict[str, Any]] = []
    for stock in sample_universe:
        price = 100.0
        prev_price: float | None = None
        for dt in bdays:
            if prev_price is None:
                daily_ret = float("nan")
            else:
                shock = float(rng.normal(drifts[stock.ticker], vols[stock.ticker]))
                price = max(10.0, prev_price * (1.0 + shock))
                daily_ret = price / prev_price - 1.0
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "ticker": stock.ticker,
                    "adj_close": float(price),
                    "daily_return": daily_ret,
                }
            )
            prev_price = price

    df = pd.DataFrame(rows)
    return df.sort_values(["date", "ticker"], kind="mergesort").reset_index(drop=True)


@pytest.fixture
def synthetic_company_facts() -> dict[str, dict[str, Any]]:
    """Minimal SEC XBRL Company Facts fixtures covering standard and financial-sector stocks."""

    def _make_standard(equity: float, ni: float, rev: float, cogs: float, assets: float, shares: float) -> dict[str, Any]:
        return {
            "facts": {
                "us-gaap": {
                    "StockholdersEquity": {
                        "units": {
                            "USD": [
                                {"filed": "2023-11-15", "end": "2023-09-30", "val": equity, "form": "10-K"},
                                {"filed": "2024-04-02", "end": "2024-03-31", "val": equity * 1.15, "form": "10-Q"},
                            ]
                        }
                    },
                    "NetIncomeLoss": {
                        "units": {
                            "USD": [
                                {
                                    "filed": "2023-11-15",
                                    "start": "2022-10-01",
                                    "end": "2023-09-30",
                                    "val": ni,
                                    "form": "10-K",
                                },
                                {
                                    "filed": "2024-05-01",
                                    "start": "2024-01-01",
                                    "end": "2024-03-31",
                                    "val": ni * 0.3,
                                    "form": "10-Q",
                                },
                            ]
                        }
                    },
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "filed": "2023-11-15",
                                    "start": "2022-10-01",
                                    "end": "2023-09-30",
                                    "val": rev,
                                    "form": "10-K",
                                }
                            ]
                        }
                    },
                    "CostOfRevenue": {
                        "units": {
                            "USD": [
                                {
                                    "filed": "2023-11-15",
                                    "start": "2022-10-01",
                                    "end": "2023-09-30",
                                    "val": cogs,
                                    "form": "10-K",
                                }
                            ]
                        }
                    },
                    "Assets": {
                        "units": {
                            "USD": [
                                {"filed": "2023-11-15", "end": "2023-09-30", "val": assets, "form": "10-K"}
                            ]
                        }
                    },
                },
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {
                            "shares": [
                                {"filed": "2023-11-15", "end": "2023-09-30", "val": shares, "form": "10-K"}
                            ]
                        }
                    }
                },
            }
        }

    def _make_financial(equity: float, ni: float, rev: float, assets: float, shares: float) -> dict[str, Any]:
        facts = _make_standard(equity, ni, rev, 0.0, assets, shares)
        del facts["facts"]["us-gaap"]["CostOfRevenue"]
        return facts

    return {
        "0000320193": _make_standard(6.0e10, 9.5e10, 3.8e11, 2.1e11, 3.5e11, 1.5e10),
        "0000789019": _make_standard(2.1e11, 7.2e10, 2.1e11, 6.5e10, 4.1e11, 7.4e9),
        "0000019617": _make_financial(3.1e11, 4.8e10, 1.5e11, 3.8e12, 2.9e9),
        "0000104169": _make_standard(8.3e10, 1.5e10, 6.1e11, 4.6e11, 2.5e11, 8.0e9),
    }


class DeterministicEmbedder:
    """Offline keyword-hash embedder producing L2-normalized vectors."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = digest[0] % self.dim
                sign = 1.0 if (digest[1] % 2 == 0) else -1.0
                out[row_idx, bucket] += sign
            norm = float(np.linalg.norm(out[row_idx]))
            if norm > 1e-12:
                out[row_idx] /= norm
            else:
                out[row_idx, 0] = 1.0
        return out


class MockHTTPResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.text = text
        self.headers = headers or {}

    def json(self) -> Any:
        return self._json_data

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def deterministic_embedder() -> DeterministicEmbedder:
    return DeterministicEmbedder(dim=16)


@pytest.fixture
def default_test_date() -> date:
    return date(2024, 4, 1)
