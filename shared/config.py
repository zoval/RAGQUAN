from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import re
from typing import Literal


LLM_CUTOFF_DATE = date(2024, 9, 30)

SURVIVORSHIP_CAVEAT = (
    "Universe uses a static contemporary constituent list (Dow 30 post-Nov 2024 and "
    "top 20 non-Dow S&P 100 large-caps). Per Kong et al. (2026), static constituent "
    "selection introduces survivorship bias and must be reported as a methodological limitation."
)

VALID_SIGNAL_SCORES: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)

SIGNAL_RUBRIC: dict[float, str] = {
    1.0: (
        "Clear, material positive operational or financial catalyst (accelerating revenue "
        "or margins, resolved litigation, raised guidance) explicitly stated in the filing."
    ),
    0.5: "Mildly positive development or easing risk factor.",
    0.0: "Neutral, routine boilerplate, mixed or ambiguous text, or suppressed by NLI gate.",
    -0.5: "Mildly negative headwind or emerging operational or cost pressure.",
    -1.0: (
        "Severe material risk (major litigation, supply-chain disruption, liquidity warning, "
        "sharp margin deterioration)."
    ),
}

_QUARTER_RE = re.compile(r"^(\d{4})Q([1-4])$")


@dataclass(frozen=True)
class UniverseStock:
    ticker: str
    yfinance_ticker: str
    cik: str
    company_name: str
    sector: str
    is_dow30: bool
    is_financial: bool


@dataclass(frozen=True)
class RebalancePoint:
    quarter_label: str
    anchor_date: date
    rebalance_date: date
    rebalance_datetime_utc: str
    is_post_cutoff: bool


@dataclass(frozen=True)
class ExperimentConfig:
    universe_preset: Literal["us_large50", "dow30"] = "us_large50"
    start_quarter: str = "2022Q1"
    end_quarter: str = "2025Q4"
    alpha_tilt: float = 0.5
    tau_grid: tuple[float, ...] = (0.30, 0.50, 0.70, 0.85, 0.95)
    default_cost_bps: float = 10.0
    robustness_cost_bps: float = 20.0
    top_k_chunks: int = 5
    chunk_size_words: int = 300
    chunk_overlap_words: int = 50
    llm_model_id: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_revision: str = "main"
    llm_temperature: float = 0.0
    llm_seed: int = 42
    embed_model_id: str = "BAAI/bge-base-en-v1.5"
    embed_dim: int = 768
    nli_model_id: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    llm_cutoff_date: date = LLM_CUTOFF_DATE
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts/01_hallucination_nli")


DOW30_TICKERS: tuple[str, ...] = (
    "AAPL",
    "AMGN",
    "AMZN",
    "AXP",
    "BA",
    "CAT",
    "CRM",
    "CSCO",
    "CVX",
    "DIS",
    "GS",
    "HD",
    "HON",
    "IBM",
    "JNJ",
    "JPM",
    "KO",
    "MCD",
    "MMM",
    "MRK",
    "MSFT",
    "NKE",
    "NVDA",
    "PG",
    "SHW",
    "TRV",
    "UNH",
    "V",
    "VZ",
    "WMT",
)

SP100_TOP20_NONDOW_TICKERS: tuple[str, ...] = (
    "GOOGL",
    "META",
    "BRK-B",
    "LLY",
    "AVGO",
    "TSLA",
    "XOM",
    "MA",
    "COST",
    "ORCL",
    "NFLX",
    "ABBV",
    "PEP",
    "TMO",
    "ADBE",
    "AMD",
    "QCOM",
    "TXN",
    "LIN",
    "PM",
)

_DOW30_STOCKS: tuple[UniverseStock, ...] = (
    UniverseStock("AAPL", "AAPL", "0000320193", "Apple Inc.", "Information Technology", True, False),
    UniverseStock("AMGN", "AMGN", "0000318154", "Amgen Inc.", "Health Care", True, False),
    UniverseStock("AMZN", "AMZN", "0001018724", "Amazon.com, Inc.", "Consumer Discretionary", True, False),
    UniverseStock("AXP", "AXP", "0000004962", "American Express Co", "Financials", True, True),
    UniverseStock("BA", "BA", "0000012927", "Boeing Co", "Industrials", True, False),
    UniverseStock("CAT", "CAT", "0000018230", "Caterpillar Inc.", "Industrials", True, False),
    UniverseStock("CRM", "CRM", "0001108524", "Salesforce, Inc.", "Information Technology", True, False),
    UniverseStock("CSCO", "CSCO", "0000858877", "Cisco Systems, Inc.", "Information Technology", True, False),
    UniverseStock("CVX", "CVX", "0000093410", "Chevron Corp", "Energy", True, False),
    UniverseStock("DIS", "DIS", "0001744489", "Walt Disney Co", "Communication Services", True, False),
    UniverseStock("GS", "GS", "0000886982", "Goldman Sachs Group Inc", "Financials", True, True),
    UniverseStock("HD", "HD", "0000354950", "Home Depot, Inc.", "Consumer Discretionary", True, False),
    UniverseStock("HON", "HON", "0000773840", "Honeywell International Inc.", "Industrials", True, False),
    UniverseStock("IBM", "IBM", "0000051143", "International Business Machines Corp", "Information Technology", True, False),
    UniverseStock("JNJ", "JNJ", "0000200406", "Johnson & Johnson", "Health Care", True, False),
    UniverseStock("JPM", "JPM", "0000019617", "JPMorgan Chase & Co", "Financials", True, True),
    UniverseStock("KO", "KO", "0000021344", "Coca-Cola Co", "Consumer Staples", True, False),
    UniverseStock("MCD", "MCD", "0000063908", "McDonald's Corp", "Consumer Discretionary", True, False),
    UniverseStock("MMM", "MMM", "0000066740", "3M Co", "Industrials", True, False),
    UniverseStock("MRK", "MRK", "0000310158", "Merck & Co., Inc.", "Health Care", True, False),
    UniverseStock("MSFT", "MSFT", "0000789019", "Microsoft Corp", "Information Technology", True, False),
    UniverseStock("NKE", "NKE", "0000320187", "Nike, Inc.", "Consumer Discretionary", True, False),
    UniverseStock("NVDA", "NVDA", "0001045810", "NVIDIA Corp", "Information Technology", True, False),
    UniverseStock("PG", "PG", "0000080424", "Procter & Gamble Co", "Consumer Staples", True, False),
    UniverseStock("SHW", "SHW", "0000089800", "Sherwin-Williams Co", "Materials", True, False),
    UniverseStock("TRV", "TRV", "0000086312", "Travelers Companies, Inc.", "Financials", True, True),
    UniverseStock("UNH", "UNH", "0000731766", "UnitedHealth Group Inc.", "Health Care", True, False),
    UniverseStock("V", "V", "0001403161", "Visa Inc.", "Financials", True, True),
    UniverseStock("VZ", "VZ", "0000732712", "Verizon Communications Inc.", "Communication Services", True, False),
    UniverseStock("WMT", "WMT", "0000104169", "Walmart Inc.", "Consumer Staples", True, False),
)

_SP100_TOP20_NONDOW_STOCKS: tuple[UniverseStock, ...] = (
    UniverseStock("GOOGL", "GOOGL", "0001652044", "Alphabet Inc.", "Communication Services", False, False),
    UniverseStock("META", "META", "0001326801", "Meta Platforms, Inc.", "Communication Services", False, False),
    UniverseStock("BRK-B", "BRK-B", "0001067983", "Berkshire Hathaway Inc.", "Financials", False, True),
    UniverseStock("LLY", "LLY", "0000059478", "Eli Lilly & Co", "Health Care", False, False),
    UniverseStock("AVGO", "AVGO", "0001730168", "Broadcom Inc.", "Information Technology", False, False),
    UniverseStock("TSLA", "TSLA", "0001318605", "Tesla, Inc.", "Consumer Discretionary", False, False),
    # Historical EXXON MOBIL CORP CIK covering 2022-2025 filings prior to late-2026 holding-company CIK 0002115436.
    UniverseStock("XOM", "XOM", "0000034088", "Exxon Mobil Corp", "Energy", False, False),
    UniverseStock("MA", "MA", "0001141391", "Mastercard Inc.", "Financials", False, True),
    UniverseStock("COST", "COST", "0000909832", "Costco Wholesale Corp", "Consumer Staples", False, False),
    UniverseStock("ORCL", "ORCL", "0001341439", "Oracle Corp", "Information Technology", False, False),
    UniverseStock("NFLX", "NFLX", "0001065280", "Netflix, Inc.", "Communication Services", False, False),
    UniverseStock("ABBV", "ABBV", "0001551152", "AbbVie Inc.", "Health Care", False, False),
    UniverseStock("PEP", "PEP", "0000077476", "PepsiCo, Inc.", "Consumer Staples", False, False),
    UniverseStock("TMO", "TMO", "0000097745", "Thermo Fisher Scientific Inc.", "Health Care", False, False),
    UniverseStock("ADBE", "ADBE", "0000796343", "Adobe Inc.", "Information Technology", False, False),
    UniverseStock("AMD", "AMD", "0000002488", "Advanced Micro Devices, Inc.", "Information Technology", False, False),
    UniverseStock("QCOM", "QCOM", "0000804328", "Qualcomm Inc.", "Information Technology", False, False),
    UniverseStock("TXN", "TXN", "0000097476", "Texas Instruments Inc.", "Information Technology", False, False),
    UniverseStock("LIN", "LIN", "0001707925", "Linde plc", "Materials", False, False),
    UniverseStock("PM", "PM", "0001413329", "Philip Morris International Inc.", "Consumer Staples", False, False),
)

US_LARGE50: tuple[UniverseStock, ...] = _DOW30_STOCKS + _SP100_TOP20_NONDOW_STOCKS


def get_universe(preset: str = "us_large50") -> list[UniverseStock]:
    if preset == "us_large50":
        return list(US_LARGE50)
    if preset == "dow30":
        return list(_DOW30_STOCKS)
    raise ValueError(f"Unknown universe preset: {preset!r}. Expected 'us_large50' or 'dow30'.")


def _parse_quarter(label: str) -> tuple[int, int]:
    match = _QUARTER_RE.match(label.strip())
    if not match:
        raise ValueError(f"Invalid quarter label {label!r}; expected format 'YYYYQ[1-4]'.")
    return int(match.group(1)), int(match.group(2))


def quarter_range(start_quarter: str, end_quarter: str) -> list[tuple[str, date]]:
    start_year, start_q = _parse_quarter(start_quarter)
    end_year, end_q = _parse_quarter(end_quarter)
    start_idx = start_year * 4 + (start_q - 1)
    end_idx = end_year * 4 + (end_q - 1)
    if start_idx > end_idx:
        raise ValueError(f"start_quarter {start_quarter!r} is after end_quarter {end_quarter!r}.")

    quarters: list[tuple[str, date]] = []
    for idx in range(start_idx, end_idx + 1):
        year, q_zero = divmod(idx, 4)
        q_num = q_zero + 1
        anchor = date(year, q_zero * 3 + 1, 1)
        quarters.append((f"{year}Q{q_num}", anchor))
    return quarters
