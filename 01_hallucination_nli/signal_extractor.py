from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Literal, Protocol

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.config import RebalancePoint, SIGNAL_RUBRIC, UniverseStock, VALID_SIGNAL_SCORES
from shared.edgar_loader import write_parquet_atomic

try:
    from .rag_index import RetrievedChunk
except ImportError:
    from rag_index import RetrievedChunk


SIGNAL_COLUMNS = [
    "rebalance_date",
    "quarter_label",
    "is_post_cutoff",
    "ticker",
    "cik",
    "mode",
    "claim",
    "score",
    "parse_status",
    "retrieved_chunk_ids",
]

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ParsedSignal:
    claim: str
    score: float
    parse_status: str


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str:
        ...


class QwenLLMClient:
    """Deterministic greedy inference client for Qwen2.5-7B-Instruct with lazy torch/transformers import."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        seed: int = 42,
        load_in_4bit: bool = True,
        revision: str = "main",
        max_new_tokens: int = 256,
    ) -> None:
        self.model_id = model_id
        self.seed = seed
        self.load_in_4bit = load_in_4bit
        self.revision = revision
        self.max_new_tokens = max_new_tokens
        self.resolved_revision: str | None = None
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
            trust_remote_code=False,
        )
        model_kwargs: dict[str, Any] = {
            "revision": self.revision,
            "device_map": "auto",
            "trust_remote_code": False,
        }
        if self.load_in_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        model.eval()

        # Clear sampling parameters when do_sample=False so transformers emits no flag warnings.
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.do_sample = False
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        self.resolved_revision = getattr(model.config, "_commit_hash", None) or self.revision
        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def generate(self, prompt: str) -> str:
        import torch

        model, tokenizer = self._load()
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        if getattr(tokenizer, "chat_template", None):
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = prompt

        inputs = tokenizer(formatted, return_tensors="pt")
        target_device = next(model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=pad_token_id,
            )

        generated_ids = output_ids[0, input_len:]
        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _format_rubric() -> str:
    lines = ["Operational 5-level sentiment rubric:"]
    for score in VALID_SIGNAL_SCORES:
        lines.append(f"- {score:+.1f}: {SIGNAL_RUBRIC[score]}")
    return "\n".join(lines)


def build_no_retrieval_prompt(ticker: str, company_name: str, rebalance_date: str) -> str:
    return (
        f"You are an equity research analyst evaluating {company_name} ({ticker}) "
        f"as of {rebalance_date} using only point-in-time information available on or before {rebalance_date}.\n\n"
        f"{_format_rubric()}\n\n"
        "Respond with ONLY a single valid JSON object matching this exact schema:\n"
        '{"claim": "<one concise factual statement supporting your score>", '
        '"score": <-1.0 | -0.5 | 0.0 | 0.5 | 1.0>}'
    )


def build_rag_prompt(
    ticker: str,
    company_name: str,
    rebalance_date: str,
    chunks: list[RetrievedChunk],
) -> str:
    excerpts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        excerpts.append(
            f"[{idx}] Form {chunk.form} | Accepted {chunk.acceptance_datetime} | "
            f"Section {chunk.section}\n{chunk.text}"
        )
    context_block = "\n\n".join(excerpts)

    return (
        f"You are an equity research analyst evaluating {company_name} ({ticker}) "
        f"as of {rebalance_date}. Base your assessment strictly on the SEC filing excerpts below.\n\n"
        f"SEC Filing Excerpts:\n{context_block}\n\n"
        f"{_format_rubric()}\n\n"
        "Write one concise factual claim grounded in the excerpts above and assign the matching discrete score.\n"
        "Respond with ONLY a single valid JSON object matching this exact schema:\n"
        '{"claim": "<one concise factual statement supported by the excerpts>", '
        '"score": <-1.0 | -0.5 | 0.0 | 0.5 | 1.0>}'
    )


def _snap_discrete_score(raw_score: Any) -> float | None:
    if isinstance(raw_score, bool) or raw_score is None:
        return None
    try:
        numeric = float(raw_score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    for valid in VALID_SIGNAL_SCORES:
        if abs(numeric - valid) <= 1e-6:
            return float(valid)
    return None


def _extract_first_json_dict(text: str) -> dict[str, Any] | None:
    candidates: list[str] = [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text)
    decoder = json.JSONDecoder()

    for candidate in candidates:
        pos = 0
        while True:
            brace_idx = candidate.find("{", pos)
            if brace_idx == -1:
                break
            try:
                obj, _ = decoder.raw_decode(candidate, brace_idx)
            except json.JSONDecodeError:
                pos = brace_idx + 1
                continue
            if isinstance(obj, dict):
                return obj
            pos = brace_idx + 1
    return None


def parse_signal_response(raw_text: str) -> ParsedSignal:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ParsedSignal(claim="", score=0.0, parse_status="fallback")

    payload = _extract_first_json_dict(raw_text)
    if payload is None:
        return ParsedSignal(claim="", score=0.0, parse_status="fallback")

    raw_claim = payload.get("claim")
    if not isinstance(raw_claim, str) or not raw_claim.strip():
        return ParsedSignal(claim="", score=0.0, parse_status="fallback")

    snapped = _snap_discrete_score(payload.get("score"))
    if snapped is None:
        return ParsedSignal(claim="", score=0.0, parse_status="fallback")

    return ParsedSignal(claim=raw_claim.strip(), score=snapped, parse_status="ok")


def _load_jsonl_cache(jsonl_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    if not jsonl_path.exists():
        return {}

    raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    non_empty = [line.strip() for line in raw_lines if line.strip()]
    records_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    had_trailing_truncation = False

    for idx, line in enumerate(non_empty):
        is_last = idx == len(non_empty) - 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            if is_last:
                had_trailing_truncation = True
                break
            continue

        if not isinstance(obj, dict):
            if is_last:
                had_trailing_truncation = True
            continue

        rec_mode = obj.get("mode")
        rec_date = obj.get("rebalance_date")
        rec_ticker = obj.get("ticker")
        if not (isinstance(rec_mode, str) and isinstance(rec_date, str) and isinstance(rec_ticker, str)):
            continue
        records_by_key[(rec_mode, rec_date, rec_ticker)] = obj

    # Rewrite clean valid records if a truncated trailing line was encountered so future appends stay line-aligned.
    if had_trailing_truncation:
        _rewrite_jsonl_atomic(list(records_by_key.values()), jsonl_path)

    return records_by_key


def _rewrite_jsonl_atomic(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}_", suffix=".tmp.jsonl")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(json.dumps(rec, ensure_ascii=True) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _normalize_cik(cik: str | int) -> str:
    raw = str(cik).strip()
    if raw.isdigit():
        return raw.zfill(10)
    return raw


def extract_signals(
    firm_dates: list[tuple[UniverseStock, RebalancePoint]],
    contexts_by_key: dict[tuple[str, str], list[RetrievedChunk]],
    llm_client: LLMClient,
    mode: Literal["no_retrieval", "rag"],
    cache_path: Path | None = None,
) -> pd.DataFrame:
    if mode not in ("no_retrieval", "rag"):
        raise ValueError(f"Unsupported extraction mode {mode!r}; expected 'no_retrieval' or 'rag'.")

    jsonl_path: Path | None = None
    parquet_path: Path | None = None
    if cache_path is not None:
        resolved = Path(cache_path)
        if resolved.suffix.lower() == ".parquet":
            jsonl_path = resolved.with_suffix(".jsonl")
            parquet_path = resolved
        else:
            jsonl_path = resolved

    cached_by_key = _load_jsonl_cache(jsonl_path) if jsonl_path is not None else {}
    rows: list[dict[str, Any]] = []

    append_handle = None
    try:
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            append_handle = jsonl_path.open("a", encoding="utf-8")

        for stock, rp in firm_dates:
            r_date_iso = rp.rebalance_date.isoformat()
            cache_key = (mode, r_date_iso, stock.ticker)

            if cache_key in cached_by_key:
                cached = cached_by_key[cache_key]
                row = {
                    "rebalance_date": r_date_iso,
                    "quarter_label": str(cached.get("quarter_label", rp.quarter_label)),
                    "is_post_cutoff": bool(cached.get("is_post_cutoff", rp.is_post_cutoff)),
                    "ticker": stock.ticker,
                    "cik": str(cached.get("cik", _normalize_cik(stock.cik))),
                    "mode": mode,
                    "claim": str(cached.get("claim", "")),
                    "score": float(cached.get("score", 0.0)),
                    "parse_status": str(cached.get("parse_status", "fallback")),
                    "retrieved_chunk_ids": str(cached.get("retrieved_chunk_ids", "[]")),
                }
                rows.append(row)
                continue

            chunks = contexts_by_key.get((stock.ticker, r_date_iso), [])
            if mode == "rag":
                chunk_ids_json = json.dumps([c.chunk_id for c in chunks], ensure_ascii=True)
                if not chunks:
                    parsed = ParsedSignal(claim="", score=0.0, parse_status="no_context")
                else:
                    prompt = build_rag_prompt(
                        ticker=stock.ticker,
                        company_name=stock.company_name,
                        rebalance_date=r_date_iso,
                        chunks=chunks,
                    )
                    parsed = parse_signal_response(llm_client.generate(prompt))
            else:
                chunk_ids_json = "[]"
                prompt = build_no_retrieval_prompt(
                    ticker=stock.ticker,
                    company_name=stock.company_name,
                    rebalance_date=r_date_iso,
                )
                parsed = parse_signal_response(llm_client.generate(prompt))

            row = {
                "rebalance_date": r_date_iso,
                "quarter_label": rp.quarter_label,
                "is_post_cutoff": bool(rp.is_post_cutoff),
                "ticker": stock.ticker,
                "cik": _normalize_cik(stock.cik),
                "mode": mode,
                "claim": parsed.claim,
                "score": float(parsed.score),
                "parse_status": parsed.parse_status,
                "retrieved_chunk_ids": chunk_ids_json,
            }
            rows.append(row)
            cached_by_key[cache_key] = row

            if append_handle is not None:
                append_handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                append_handle.flush()
    finally:
        if append_handle is not None:
            append_handle.close()

    df = pd.DataFrame(rows, columns=SIGNAL_COLUMNS)
    if not df.empty:
        df["is_post_cutoff"] = df["is_post_cutoff"].astype(bool)
        df["score"] = df["score"].astype(float)

    if parquet_path is not None:
        write_parquet_atomic(df, parquet_path)

    return df
