from __future__ import annotations

from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Iterable

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests

from shared.config import UniverseStock
from shared.prices_loader import get_pit_close_prices

DEFAULT_SEC_USER_AGENT = "RAGQUAN Research contact@ragquan.org"
SEC_SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik10}.json"
SEC_ARCHIVE_SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/{filename}"
SEC_FILING_URL_TEMPLATE = (
    "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodashes}/{primary_document}"
)
SEC_COMPANY_FACTS_URL_TEMPLATE = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

MIN_REQUEST_INTERVAL_SEC = 0.125
DEFAULT_REQUEST_TIMEOUT_SEC = 30.0
DEFAULT_MAX_RETRIES = 4
MIN_SECTION_CHARS = 200

FILING_SECTIONS_COLUMNS = [
    "cik",
    "ticker",
    "accession_number",
    "form",
    "filing_date",
    "report_date",
    "acceptance_datetime",
    "section",
    "raw_section_label",
    "text",
]

PIT_FUNDAMENTALS_COLUMNS = [
    "rebalance_date",
    "ticker",
    "cik",
    "book_equity",
    "net_income",
    "revenue",
    "cogs",
    "gross_profit",
    "total_assets",
    "shares_outstanding",
    "market_cap",
    "book_to_market",
    "earnings_to_price",
    "gross_profitability",
    "latest_fact_filed",
]

_BOOK_EQUITY_TAGS = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
_NET_INCOME_TAGS = ("NetIncomeLoss", "ProfitLoss")
_REVENUE_TAGS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)
_COGS_TAGS = (
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
)
_GROSS_PROFIT_TAGS = ("GrossProfit",)
_TOTAL_ASSETS_TAGS = ("Assets",)
_SHARES_TAGS = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)

_RATE_LOCK = threading.Lock()
_LAST_REQUEST_MONOTONIC: float | None = None

_HEADING_TAIL = (
    r"(?:[ \t]*\([^)\n]{1,30}\))?"
    r"(?:[ \t\.\-\u2013\u2014]*(?:\d+|F-\d+))?"
    r"[ \t\.\:\-\u2013\u2014]*$"
)

_ITEM_1A_10K_START_RE = re.compile(
    r"^\s*Item\s+1A\b[\s\.\:\-\u2013\u2014]*Risk\s+Factors\b" + _HEADING_TAIL,
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_1A_10K_END_RE = re.compile(
    r"^\s*Item\s+(?:1B|1C|2)\b(?:\s*[\.\:\-\u2013\u2014]|(?=\s+[A-Z]|\s*$))",
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_7_10K_START_RE = re.compile(
    r"^\s*Item\s+7(?!A)\b[\s\.\:\-\u2013\u2014]*Management(?:'|\u2019)?s\s+Discussion\s+and\s+Analysis"
    r"(?:\s+of\s+Financial\s+Condition\s+and\s+Results\s+of\s+Operations)?" + _HEADING_TAIL,
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_7_10K_END_RE = re.compile(
    r"^\s*Item\s+(?:7A|8)\b(?:\s*[\.\:\-\u2013\u2014]|(?=\s+[A-Z]|\s*$))",
    re.IGNORECASE | re.MULTILINE,
)

_ITEM_1A_10Q_START_RE = re.compile(
    r"^\s*(?:Part\s+II[\s,\.\:\-\u2013\u2014]+)?Item\s+1A\b[\s\.\:\-\u2013\u2014]*Risk\s+Factors\b"
    + _HEADING_TAIL,
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_1A_10Q_END_RE = re.compile(
    r"^\s*(?:Item\s+(?:2|3|4|5|6)\b(?:\s*[\.\:\-\u2013\u2014]|(?=\s+[A-Z]|\s*$))|SIGNATURES\b)",
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_7_10Q_START_RE = re.compile(
    r"^\s*(?:Part\s+I(?!I)[\s,\.\:\-\u2013\u2014]+)?Item\s+2\b[\s\.\:\-\u2013\u2014]*"
    r"Management(?:'|\u2019)?s\s+Discussion\s+and\s+Analysis"
    r"(?:\s+of\s+Financial\s+Condition\s+and\s+Results\s+of\s+Operations)?" + _HEADING_TAIL,
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_7_10Q_END_RE = re.compile(
    r"^\s*(?:Item\s+(?:3|4)\b(?:\s*[\.\:\-\u2013\u2014]|(?=\s+[A-Z]|\s*$))"
    r"|Part\s+II\b(?:\s*[\.\:\-\u2013\u2014]|(?=\s|$)))",
    re.IGNORECASE | re.MULTILINE,
)


def get_sec_user_agent() -> str:
    raw = os.environ.get("RAGQUAN_SEC_USER_AGENT")
    ua = DEFAULT_SEC_USER_AGENT if raw is None else raw.strip()
    if not ua:
        raise ValueError("RAGQUAN_SEC_USER_AGENT must be a non-empty string.")
    return ua


def write_parquet_atomic(df: pd.DataFrame, path: Path | str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}_",
        suffix=".tmp.parquet",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_bytes_atomic(payload: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}_",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        tmp_path = Path(tmp_name)
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(data: Any, path: Path) -> None:
    encoded = json.dumps(data, ensure_ascii=True).encode("utf-8")
    _write_bytes_atomic(encoded, path)


def _pad_cik(cik: str | int) -> str:
    digits = str(cik).strip()
    if not digits.isdigit():
        raise ValueError(f"Invalid CIK value: {cik!r}")
    return digits.zfill(10)


def _coerce_date(value: date | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("Retry-After")
        if raw is None:
            raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except ValueError:
        return None
    return max(val, 0.0)


def _sec_get(
    url: str,
    http_client: Any | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Any:
    user_agent = get_sec_user_agent()
    if http_client is None:
        with requests.Session() as owned_session:
            return _sec_get_with_client(
                url=url,
                client=owned_session,
                user_agent=user_agent,
                sleep_fn=sleep_fn,
                timeout=timeout,
                max_retries=max_retries,
            )
    return _sec_get_with_client(
        url=url,
        client=http_client,
        user_agent=user_agent,
        sleep_fn=sleep_fn,
        timeout=timeout,
        max_retries=max_retries,
    )


def _sec_get_with_client(
    url: str,
    client: Any,
    user_agent: str,
    sleep_fn: Callable[[float], None] | None,
    timeout: float,
    max_retries: int,
) -> Any:
    global _LAST_REQUEST_MONOTONIC

    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    headers = {
        "User-Agent": user_agent,
        "Accept": "application/json, text/html, application/xhtml+xml, */*",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        with _RATE_LOCK:
            now = time.monotonic()
            if _LAST_REQUEST_MONOTONIC is not None:
                elapsed = now - _LAST_REQUEST_MONOTONIC
                if elapsed < MIN_REQUEST_INTERVAL_SEC:
                    sleeper(MIN_REQUEST_INTERVAL_SEC - elapsed)
            _LAST_REQUEST_MONOTONIC = time.monotonic()

        try:
            response = client.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            sleeper(float(2**attempt))
            continue

        status = getattr(response, "status_code", 200)
        if status in (429, 503):
            if attempt >= max_retries:
                if hasattr(response, "raise_for_status"):
                    response.raise_for_status()
                raise RuntimeError(f"SEC request failed with status {status}: {url}")
            retry_after = _parse_retry_after(getattr(response, "headers", None))
            wait_sec = max(retry_after or 0.0, float(2**attempt))
            sleeper(wait_sec)
            continue

        if status >= 400:
            if hasattr(response, "raise_for_status"):
                response.raise_for_status()
            raise RuntimeError(f"SEC request failed with status {status}: {url}")

        return response

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"SEC request exhausted retries: {url}")


def normalize_acceptance_datetime(raw_value: str) -> str:
    if not isinstance(raw_value, str):
        raise ValueError("acceptanceDateTime must be a non-empty string.")
    cleaned = raw_value.strip()
    if not cleaned:
        raise ValueError("acceptanceDateTime must not be empty.")

    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y%m%d%H%M%S"):
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue

    # Accept explicit timezone offsets while rejecting date-only strings.
    if "T" in cleaned or " " in cleaned:
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(f"Malformed acceptanceDateTime: {raw_value!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    raise ValueError(f"Malformed acceptanceDateTime: {raw_value!r}")


def strip_sec_html(html: str) -> str:
    if not html:
        return ""
    text_in = html.replace("\xa0", " ").replace("&nbsp;", " ")
    soup = BeautifulSoup(text_in, "html.parser")

    for tag in soup.find_all(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    raw_text = raw_text.replace("\xa0", " ").replace("\u200b", "")
    raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _extract_best_section(
    text: str,
    start_re: re.Pattern[str],
    end_re: re.Pattern[str],
) -> tuple[str, str] | None:
    starts = list(start_re.finditer(text))
    if not starts:
        return None

    bounded_best: tuple[str, str] | None = None
    bounded_len = 0
    unbounded_best: tuple[str, str] | None = None
    unbounded_len = 0

    for idx, match in enumerate(starts):
        content_start = match.end()
        next_same_start = starts[idx + 1].start() if idx + 1 < len(starts) else len(text)
        end_match = end_re.search(text, pos=content_start, endpos=next_same_start)
        content_end = end_match.start() if end_match is not None else next_same_start

        body = text[content_start:content_end].strip()
        if len(body) < MIN_SECTION_CHARS:
            continue

        raw_label = " ".join(match.group(0).split())
        # Prefer candidates terminated by end_re (or the final heading) over TOC spans hitting another start match.
        is_bounded = end_match is not None or idx + 1 == len(starts)
        if is_bounded:
            if len(body) > bounded_len:
                bounded_best = (raw_label, body)
                bounded_len = len(body)
        elif len(body) > unbounded_len:
            unbounded_best = (raw_label, body)
            unbounded_len = len(body)

    return bounded_best if bounded_best is not None else unbounded_best


def parse_filing_sections(text: str, form: str) -> dict[str, tuple[str, str]]:
    if not text:
        return {}
    form_norm = form.strip().upper()
    if form_norm == "10-K":
        specs = (
            ("item_1a", _ITEM_1A_10K_START_RE, _ITEM_1A_10K_END_RE),
            ("item_7", _ITEM_7_10K_START_RE, _ITEM_7_10K_END_RE),
        )
    elif form_norm == "10-Q":
        specs = (
            ("item_1a", _ITEM_1A_10Q_START_RE, _ITEM_1A_10Q_END_RE),
            ("item_7", _ITEM_7_10Q_START_RE, _ITEM_7_10Q_END_RE),
        )
    else:
        return {}

    extracted: dict[str, tuple[str, str]] = {}
    for canonical_key, start_re, end_re in specs:
        result = _extract_best_section(text, start_re, end_re)
        if result is not None:
            extracted[canonical_key] = result
    return extracted


def _load_or_fetch_json(
    url: str,
    cache_path: Path | None,
    http_client: Any | None,
    sleep_fn: Callable[[float], None] | None,
) -> dict[str, Any]:
    if cache_path is not None and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    response = _sec_get(url, http_client=http_client, sleep_fn=sleep_fn)
    data = response.json()
    if cache_path is not None:
        _write_json_atomic(data, cache_path)
    return data


def _iter_submission_records(block: dict[str, Any]) -> Iterable[dict[str, str]]:
    forms = block.get("form") or []
    accessions = block.get("accessionNumber") or []
    filing_dates = block.get("filingDate") or []
    report_dates = block.get("reportDate") or []
    acceptance_dts = block.get("acceptanceDateTime") or []
    primary_docs = block.get("primaryDocument") or []

    count = min(
        len(forms),
        len(accessions),
        len(filing_dates),
        len(acceptance_dts),
        len(primary_docs),
    )
    for i in range(count):
        yield {
            "form": str(forms[i] or "").strip(),
            "accessionNumber": str(accessions[i] or "").strip(),
            "filingDate": str(filing_dates[i] or "").strip(),
            "reportDate": str(report_dates[i] or "").strip() if i < len(report_dates) else "",
            "acceptanceDateTime": str(acceptance_dts[i] or "").strip(),
            "primaryDocument": str(primary_docs[i] or "").strip(),
        }


def _collect_cik_filing_blocks(
    cik10: str,
    start_date: date,
    end_date: date,
    cache_dir: Path | None,
    http_client: Any | None,
    sleep_fn: Callable[[float], None] | None,
) -> list[dict[str, Any]]:
    sub_cache = cache_dir / f"CIK{cik10}_submissions.json" if cache_dir is not None else None
    root = _load_or_fetch_json(
        SEC_SUBMISSIONS_URL_TEMPLATE.format(cik10=cik10),
        sub_cache,
        http_client,
        sleep_fn,
    )
    filings = root.get("filings") or {}
    blocks: list[dict[str, Any]] = []
    recent = filings.get("recent")
    if isinstance(recent, dict):
        blocks.append(recent)

    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()
    for file_entry in filings.get("files") or []:
        if not isinstance(file_entry, dict):
            continue
        raw_name = str(file_entry.get("name") or "").strip()
        if not raw_name:
            continue
        filing_from = str(file_entry.get("filingFrom") or "").strip()
        filing_to = str(file_entry.get("filingTo") or "").strip()
        if filing_to and filing_to[:10] < start_iso:
            continue
        if filing_from and filing_from[:10] > end_iso:
            continue

        safe_name = Path(raw_name).name
        archive_cache = cache_dir / safe_name if cache_dir is not None else None
        archive_data = _load_or_fetch_json(
            SEC_ARCHIVE_SUBMISSIONS_URL_TEMPLATE.format(filename=safe_name),
            archive_cache,
            http_client,
            sleep_fn,
        )
        if "accessionNumber" in archive_data:
            blocks.append(archive_data)
        elif isinstance(archive_data.get("filings"), dict) and isinstance(
            archive_data["filings"].get("recent"), dict
        ):
            blocks.append(archive_data["filings"]["recent"])

    return blocks


def _load_or_fetch_filing_text(
    cik10: str,
    accession_number: str,
    primary_document: str,
    cache_dir: Path | None,
    http_client: Any | None,
    sleep_fn: Callable[[float], None] | None,
) -> str:
    acc_nodashes = accession_number.replace("-", "")
    safe_doc = Path(primary_document).name
    cache_path = (
        cache_dir / "filings" / cik10 / f"{acc_nodashes}_{safe_doc}"
        if cache_dir is not None
        else None
    )
    if cache_path is not None and cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")

    url = SEC_FILING_URL_TEMPLATE.format(
        cik_int=int(cik10),
        accession_nodashes=acc_nodashes,
        primary_document=primary_document.lstrip("/"),
    )
    response = _sec_get(url, http_client=http_client, sleep_fn=sleep_fn)
    raw_html = response.text
    if cache_path is not None:
        _write_bytes_atomic(raw_html.encode("utf-8"), cache_path)
    return raw_html


def fetch_filings_sections(
    universe: list[UniverseStock],
    start_date: date,
    end_date: date,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
    cache_dir: Path | None = None,
    http_client: Any | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    if http_client is None:
        with requests.Session() as owned_session:
            return _fetch_filings_sections_with_client(
                universe=universe,
                start_date=start_date,
                end_date=end_date,
                forms=forms,
                cache_dir=cache_dir,
                http_client=owned_session,
                sleep_fn=sleep_fn,
            )
    return _fetch_filings_sections_with_client(
        universe=universe,
        start_date=start_date,
        end_date=end_date,
        forms=forms,
        cache_dir=cache_dir,
        http_client=http_client,
        sleep_fn=sleep_fn,
    )


def _fetch_filings_sections_with_client(
    universe: list[UniverseStock],
    start_date: date,
    end_date: date,
    forms: tuple[str, ...],
    cache_dir: Path | None,
    http_client: Any,
    sleep_fn: Callable[[float], None] | None,
) -> pd.DataFrame:
    start_dt = _coerce_date(start_date)
    end_dt = _coerce_date(end_date)
    allowed_forms = {
        f.strip().upper()
        for f in forms
        if f and not f.strip().upper().endswith("/A")
    }
    cache_root = Path(cache_dir) if cache_dir is not None else None

    rows: list[dict[str, str]] = []
    seen_filings: set[tuple[str, str]] = set()

    for stock in universe:
        cik10 = _pad_cik(stock.cik)
        blocks = _collect_cik_filing_blocks(
            cik10=cik10,
            start_date=start_dt,
            end_date=end_dt,
            cache_dir=cache_root,
            http_client=http_client,
            sleep_fn=sleep_fn,
        )

        for block in blocks:
            for rec in _iter_submission_records(block):
                form = rec["form"].upper()
                if form.endswith("/A") or form not in allowed_forms:
                    continue

                accession_number = rec["accessionNumber"]
                primary_document = rec["primaryDocument"]
                if not accession_number or not primary_document:
                    continue

                try:
                    filing_dt = _coerce_date(rec["filingDate"])
                except ValueError:
                    continue
                if filing_dt < start_dt or filing_dt > end_dt:
                    continue

                try:
                    acceptance_utc = normalize_acceptance_datetime(rec["acceptanceDateTime"])
                except ValueError:
                    continue

                dedup_key = (cik10, accession_number)
                if dedup_key in seen_filings:
                    continue
                seen_filings.add(dedup_key)

                raw_html = _load_or_fetch_filing_text(
                    cik10=cik10,
                    accession_number=accession_number,
                    primary_document=primary_document,
                    cache_dir=cache_root,
                    http_client=http_client,
                    sleep_fn=sleep_fn,
                )
                plain_text = strip_sec_html(raw_html)
                sections = parse_filing_sections(plain_text, form)
                for section_key, (raw_label, section_text) in sections.items():
                    rows.append(
                        {
                            "cik": cik10,
                            "ticker": stock.ticker,
                            "accession_number": accession_number,
                            "form": form,
                            "filing_date": filing_dt.isoformat(),
                            "report_date": rec["reportDate"][:10] if rec["reportDate"] else "",
                            "acceptance_datetime": acceptance_utc,
                            "section": section_key,
                            "raw_section_label": raw_label,
                            "text": section_text,
                        }
                    )

    df = pd.DataFrame(rows, columns=FILING_SECTIONS_COLUMNS)
    if not df.empty:
        df = df.sort_values(
            ["acceptance_datetime", "ticker", "section"],
            kind="mergesort",
        ).reset_index(drop=True)
    if cache_root is not None:
        write_parquet_atomic(df, cache_root / "filings_sections.parquet")
    return df


def fetch_company_facts(
    cik: str,
    cache_dir: Path | None = None,
    http_client: Any | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    cik10 = _pad_cik(cik)
    cache_path = Path(cache_dir) / f"CIK{cik10}_companyfacts.json" if cache_dir is not None else None
    return _load_or_fetch_json(
        SEC_COMPANY_FACTS_URL_TEMPLATE.format(cik10=cik10),
        cache_path,
        http_client,
        sleep_fn,
    )


def _lookup_company_facts(
    company_facts_by_cik: dict[str, dict[str, Any]],
    cik10: str,
) -> dict[str, Any]:
    if cik10 in company_facts_by_cik:
        return company_facts_by_cik[cik10]
    unpadded = str(int(cik10))
    if unpadded in company_facts_by_cik:
        return company_facts_by_cik[unpadded]
    for key, value in company_facts_by_cik.items():
        try:
            if _pad_cik(key) == cik10:
                return value
        except ValueError:
            continue
    return {}


def _extract_unit_facts(
    company_facts: dict[str, Any],
    taxonomy: str,
    tag: str,
    preferred_unit: str,
) -> list[dict[str, Any]]:
    facts_root = company_facts.get("facts")
    if not isinstance(facts_root, dict):
        return []
    tax_dict = facts_root.get(taxonomy)
    if not isinstance(tax_dict, dict):
        return []
    concept = tax_dict.get(tag)
    if not isinstance(concept, dict):
        return []
    units = concept.get("units")
    if not isinstance(units, dict) or not units:
        return []
    if preferred_unit in units and isinstance(units[preferred_unit], list):
        return units[preferred_unit]
    for candidate_list in units.values():
        if isinstance(candidate_list, list):
            return candidate_list
    return []


def _parse_fact_date(raw: Any) -> date | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw.strip()[:10])
    except ValueError:
        return None


def _parse_numeric_val(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val):
        return None
    return val


def _flow_scale_for_bucket(form: str, days: int) -> float | None:
    if form == "10-K":
        if 330 <= days <= 380:
            return 1.0
        return None
    if form == "10-Q":
        if 75 <= days <= 110:
            return 4.0
        if 165 <= days <= 200:
            return 2.0
        if 250 <= days <= 290:
            return 4.0 / 3.0
        if 330 <= days <= 380:
            return 1.0
        return None
    return None


def _select_instant_fact(
    company_facts: dict[str, Any],
    tag_specs: Iterable[tuple[str, str]],
    rebalance_date: date,
    preferred_unit: str,
) -> tuple[float, date] | None:
    candidates_std: list[tuple[date, date, int, int, float]] = []
    candidates_other: list[tuple[date, date, int, int, float]] = []

    for priority_idx, (taxonomy, tag) in enumerate(tag_specs):
        for fact in _extract_unit_facts(company_facts, taxonomy, tag, preferred_unit):
            if not isinstance(fact, dict):
                continue
            filed_dt = _parse_fact_date(fact.get("filed"))
            end_dt = _parse_fact_date(fact.get("end"))
            val = _parse_numeric_val(fact.get("val"))
            if filed_dt is None or end_dt is None or val is None:
                continue
            if filed_dt > rebalance_date:
                continue

            form = str(fact.get("form") or "").strip().upper()
            form_rank = 1 if form == "10-K" else 0
            entry = (filed_dt, end_dt, form_rank, -priority_idx, val)
            if form in ("10-K", "10-Q"):
                candidates_std.append(entry)
            else:
                candidates_other.append(entry)

    pool = candidates_std if candidates_std else candidates_other
    if not pool:
        return None
    best = max(pool, key=lambda item: item[:4])
    return best[4], best[0]


def _select_flow_fact(
    company_facts: dict[str, Any],
    tags: Iterable[str],
    rebalance_date: date,
    preferred_unit: str = "USD",
) -> tuple[float, date] | None:
    valid_bucket_std: list[tuple[date, date, int, int, int, float]] = []
    nonstandard_std: list[tuple[date, date, int, int, int, float]] = []
    fallback_other: list[tuple[date, date, int, int, int, float]] = []

    for priority_idx, tag in enumerate(tags):
        for fact in _extract_unit_facts(company_facts, "us-gaap", tag, preferred_unit):
            if not isinstance(fact, dict):
                continue
            filed_dt = _parse_fact_date(fact.get("filed"))
            end_dt = _parse_fact_date(fact.get("end"))
            start_dt = _parse_fact_date(fact.get("start"))
            val = _parse_numeric_val(fact.get("val"))
            if filed_dt is None or end_dt is None or val is None:
                continue
            if filed_dt > rebalance_date:
                continue

            form = str(fact.get("form") or "").strip().upper()
            days = (end_dt - start_dt).days if start_dt is not None else -1

            if form in ("10-K", "10-Q"):
                scale = _flow_scale_for_bucket(form, days) if days >= 0 else None
                form_rank = 1 if form == "10-K" else 0
                if scale is not None:
                    valid_bucket_std.append(
                        (filed_dt, end_dt, form_rank, days, -priority_idx, val * scale)
                    )
                else:
                    nonstandard_std.append(
                        (filed_dt, end_dt, form_rank, days, -priority_idx, val)
                    )
            else:
                scale = 1.0
                if 330 <= days <= 380:
                    scale = 1.0
                elif 75 <= days <= 110:
                    scale = 4.0
                elif 165 <= days <= 200:
                    scale = 2.0
                elif 250 <= days <= 290:
                    scale = 4.0 / 3.0
                fallback_other.append(
                    (filed_dt, end_dt, 0, days, -priority_idx, val * scale)
                )

    # Ignore non-standard durations whenever any valid 10-K/10-Q bucket exists.
    pool = valid_bucket_std or nonstandard_std or fallback_other
    if not pool:
        return None
    best = max(pool, key=lambda item: item[:5])
    return best[5], best[0]


def compute_pit_fundamentals_for_date(
    company_facts_by_cik: dict[str, dict[str, Any]],
    rebalance_date: date,
    pit_prices: pd.Series,
    universe: list[UniverseStock],
) -> pd.DataFrame:
    r_date = _coerce_date(rebalance_date)
    r_date_iso = r_date.isoformat()
    rows: list[dict[str, Any]] = []

    for stock in universe:
        cik10 = _pad_cik(stock.cik)
        facts = _lookup_company_facts(company_facts_by_cik, cik10)
        filed_dates: list[date] = []

        def _unpack(selected: tuple[float, date] | None) -> float:
            if selected is None:
                return float("nan")
            filed_dates.append(selected[1])
            return float(selected[0])

        equity_res = _select_instant_fact(
            facts,
            [("us-gaap", t) for t in _BOOK_EQUITY_TAGS],
            r_date,
            "USD",
        )
        if equity_res is not None:
            book_equity = _unpack(equity_res)
        else:
            assets_res = _select_instant_fact(facts, [("us-gaap", "Assets")], r_date, "USD")
            liab_res = _select_instant_fact(facts, [("us-gaap", "Liabilities")], r_date, "USD")
            if assets_res is not None and liab_res is not None:
                book_equity = _unpack(assets_res) - _unpack(liab_res)
            else:
                book_equity = float("nan")

        net_income = _unpack(_select_flow_fact(facts, _NET_INCOME_TAGS, r_date, "USD"))
        rev_res = _select_flow_fact(facts, _REVENUE_TAGS, r_date, "USD")
        cogs_res = _select_flow_fact(facts, _COGS_TAGS, r_date, "USD")
        gp_res = _select_flow_fact(facts, _GROSS_PROFIT_TAGS, r_date, "USD")

        revenue = _unpack(rev_res)
        cogs = _unpack(cogs_res)

        if gp_res is not None and (
            rev_res is None
            or cogs_res is None
            or gp_res[1] >= min(rev_res[1], cogs_res[1])
        ):
            gross_profit = _unpack(gp_res)
        elif np.isfinite(revenue) and np.isfinite(cogs):
            gross_profit = revenue - cogs
        else:
            gross_profit = float("nan")

        total_assets = _unpack(
            _select_instant_fact(
                facts, [("us-gaap", t) for t in _TOTAL_ASSETS_TAGS], r_date, "USD"
            )
        )
        shares_outstanding = _unpack(
            _select_instant_fact(facts, _SHARES_TAGS, r_date, "shares")
        )

        raw_price = pit_prices.get(stock.ticker, np.nan) if pit_prices is not None else np.nan
        try:
            pit_price = float(raw_price)
        except (TypeError, ValueError):
            pit_price = float("nan")

        if (
            np.isfinite(pit_price)
            and pit_price > 0.0
            and np.isfinite(shares_outstanding)
            and shares_outstanding > 0.0
        ):
            market_cap = pit_price * shares_outstanding
        else:
            market_cap = float("nan")

        book_to_market = (
            book_equity / market_cap
            if np.isfinite(market_cap) and market_cap > 0.0 and np.isfinite(book_equity)
            else float("nan")
        )
        earnings_to_price = (
            net_income / market_cap
            if np.isfinite(market_cap) and market_cap > 0.0 and np.isfinite(net_income)
            else float("nan")
        )
        gross_profitability = (
            gross_profit / total_assets
            if np.isfinite(total_assets) and total_assets > 0.0 and np.isfinite(gross_profit)
            else float("nan")
        )
        latest_fact_filed = max(filed_dates).isoformat() if filed_dates else None

        rows.append(
            {
                "rebalance_date": r_date_iso,
                "ticker": stock.ticker,
                "cik": cik10,
                "book_equity": book_equity,
                "net_income": net_income,
                "revenue": revenue,
                "cogs": cogs,
                "gross_profit": gross_profit,
                "total_assets": total_assets,
                "shares_outstanding": shares_outstanding,
                "market_cap": market_cap,
                "book_to_market": book_to_market,
                "earnings_to_price": earnings_to_price,
                "gross_profitability": gross_profitability,
                "latest_fact_filed": latest_fact_filed,
            }
        )

    return pd.DataFrame(rows, columns=PIT_FUNDAMENTALS_COLUMNS)


def compute_pit_fundamentals(
    company_facts_by_cik: dict[str, dict[str, Any]],
    rebalance_dates: list[date],
    prices_df: pd.DataFrame,
    universe: list[UniverseStock],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for r_date in rebalance_dates:
        coerced = _coerce_date(r_date)
        pit_prices = get_pit_close_prices(prices_df, coerced)
        frame = compute_pit_fundamentals_for_date(
            company_facts_by_cik=company_facts_by_cik,
            rebalance_date=coerced,
            pit_prices=pit_prices,
            universe=universe,
        )
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=PIT_FUNDAMENTALS_COLUMNS)
    return pd.concat(frames, ignore_index=True)
