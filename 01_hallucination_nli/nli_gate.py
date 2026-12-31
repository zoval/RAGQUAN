from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from .rag_index import RetrievedChunk
except ImportError:
    from rag_index import RetrievedChunk


DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

NLILabel = Literal["entailment", "neutral", "contradiction"]

NLI_OUTPUT_COLUMNS: list[str] = [
    "rebalance_date",
    "quarter_label",
    "is_post_cutoff",
    "ticker",
    "cik",
    "mode",
    "claim",
    "raw_score",
    "parse_status",
    "p_entail",
    "p_neutral",
    "p_contradiction",
    "nli_label",
    "best_chunk_id",
]


@dataclass(frozen=True)
class NLIVerificationResult:
    p_entail: float
    p_neutral: float
    p_contradiction: float
    nli_label: NLILabel
    best_chunk_id: str


class NLIModel(Protocol):
    def predict_proba(self, premise: str, hypothesis: str) -> dict[str, float]:
        ...


def _normalize_id2label_name(raw_label: str) -> NLILabel:
    label = str(raw_label).strip().lower()
    if label in ("entailment", "entail", "entailed"):
        return "entailment"
    if label in ("neutral", "neut"):
        return "neutral"
    if label in ("contradiction", "contradict", "contradicts"):
        return "contradiction"
    if "entail" in label and "not" not in label:
        return "entailment"
    if "contradict" in label:
        return "contradiction"
    if "neutral" in label:
        return "neutral"
    raise ValueError(f"Unrecognized NLI label {raw_label!r} in model id2label mapping.")


def _parse_id2label_map(id2label: dict[Any, str]) -> dict[int, NLILabel]:
    if not id2label:
        raise ValueError("Model config id2label mapping must not be empty.")
    parsed: dict[int, NLILabel] = {}
    for raw_idx, raw_name in id2label.items():
        parsed[int(raw_idx)] = _normalize_id2label_name(raw_name)
    required: set[NLILabel] = {"entailment", "neutral", "contradiction"}
    if not required.issubset(set(parsed.values())):
        raise ValueError(
            f"Model id2label must cover {sorted(required)}, got {sorted(set(parsed.values()))}."
        )
    return parsed


class DeBERTaNLIModel:
    def __init__(
        self,
        model_id: str = DEFAULT_NLI_MODEL_ID,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.device = device
        self._torch: Any | None = None
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._index_to_label: dict[int, NLILabel] | None = None

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None and self._index_to_label is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = resolved_device
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(resolved_device)
        self._model.eval()
        self._index_to_label = _parse_id2label_map(dict(self._model.config.id2label))

    def predict_proba(self, premise: str, hypothesis: str) -> dict[str, float]:
        self._load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._index_to_label is not None

        inputs = self._tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self._torch.no_grad():
            logits = self._model(**inputs).logits[0]
            probs = self._torch.softmax(logits.float(), dim=-1).detach().cpu().tolist()

        out: dict[str, float] = {
            "entailment": 0.0,
            "neutral": 0.0,
            "contradiction": 0.0,
        }
        for idx, prob in enumerate(probs):
            label = self._index_to_label[idx]
            out[label] += float(prob)

        total = sum(out.values())
        if total > 0.0:
            out = {k: v / total for k, v in out.items()}
        return out


def _argmax_nli_label(p_entail: float, p_neutral: float, p_contradiction: float) -> NLILabel:
    # Break exact probability ties conservatively toward neutral rather than entailment.
    candidates: list[tuple[float, NLILabel]] = [
        (p_neutral, "neutral"),
        (p_contradiction, "contradiction"),
        (p_entail, "entailment"),
    ]
    best_prob = candidates[0][0]
    best_label: NLILabel = candidates[0][1]
    for prob, label in candidates[1:]:
        if prob > best_prob:
            best_prob = prob
            best_label = label
    return best_label


def verify_claim_against_chunks(
    claim: str,
    chunks: list[RetrievedChunk],
    nli_model: NLIModel,
) -> NLIVerificationResult:
    if not isinstance(claim, str) or not claim.strip() or not chunks:
        return NLIVerificationResult(
            p_entail=0.0,
            p_neutral=1.0,
            p_contradiction=0.0,
            nli_label="neutral",
            best_chunk_id="",
        )

    best_p_entail = -1.0
    best_result: NLIVerificationResult | None = None

    for chunk in chunks:
        probs = nli_model.predict_proba(premise=chunk.text, hypothesis=claim)
        p_entail = float(probs.get("entailment", 0.0))
        p_neutral = float(probs.get("neutral", 0.0))
        p_contradiction = float(probs.get("contradiction", 0.0))
        if p_entail > best_p_entail:
            best_p_entail = p_entail
            best_result = NLIVerificationResult(
                p_entail=p_entail,
                p_neutral=p_neutral,
                p_contradiction=p_contradiction,
                nli_label=_argmax_nli_label(p_entail, p_neutral, p_contradiction),
                best_chunk_id=chunk.chunk_id,
            )

    if best_result is None:
        return NLIVerificationResult(
            p_entail=0.0,
            p_neutral=1.0,
            p_contradiction=0.0,
            nli_label="neutral",
            best_chunk_id="",
        )
    return best_result


def _normalize_date_str(value: Any) -> str:
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value).strip()[:10]


def _load_nli_jsonl_cache(cache_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not cache_path.exists():
        return records

    raw_text = cache_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    last_idx = len(lines) - 1

    for idx, line in enumerate(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            # Ignore truncated trailing line caused by mid-write disconnects.
            if idx == last_idx:
                continue
            raise
        if not isinstance(payload, dict):
            continue
        if not all(k in payload for k in ("mode", "rebalance_date", "ticker")):
            continue
        key = (
            str(payload["mode"]),
            _normalize_date_str(payload["rebalance_date"]),
            str(payload["ticker"]),
        )
        records[key] = payload
    return records


def verify_nli_batch(
    signals_df: pd.DataFrame,
    contexts_by_key: dict[tuple[str, str], list[RetrievedChunk]],
    nli_model: NLIModel,
    cache_path: Path | None = None,
) -> pd.DataFrame:
    if signals_df.empty:
        return pd.DataFrame(columns=NLI_OUTPUT_COLUMNS)

    cached_by_key = _load_nli_jsonl_cache(cache_path) if cache_path is not None else {}
    score_col = "raw_score" if "raw_score" in signals_df.columns else "score"

    cache_fh = None
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_fh = cache_path.open("a", encoding="utf-8")

    rows_out: list[dict[str, Any]] = []
    try:
        for _, row in signals_df.iterrows():
            rebalance_date = _normalize_date_str(row["rebalance_date"])
            ticker = str(row["ticker"])
            mode = str(row["mode"])
            key = (mode, rebalance_date, ticker)

            if key in cached_by_key:
                rec = dict(cached_by_key[key])
                rec["rebalance_date"] = _normalize_date_str(rec["rebalance_date"])
                rec["is_post_cutoff"] = bool(rec["is_post_cutoff"])
                rec["raw_score"] = float(rec["raw_score"])
                rec["p_entail"] = float(rec["p_entail"])
                rec["p_neutral"] = float(rec["p_neutral"])
                rec["p_contradiction"] = float(rec["p_contradiction"])
                rows_out.append({col: rec[col] for col in NLI_OUTPUT_COLUMNS})
                continue

            claim_val = row.get("claim", "")
            claim = "" if pd.isna(claim_val) else str(claim_val)
            raw_score_val = row.get(score_col, 0.0)
            raw_score = 0.0 if pd.isna(raw_score_val) else float(raw_score_val)
            chunks = contexts_by_key.get((ticker, rebalance_date), [])

            ver = verify_claim_against_chunks(claim=claim, chunks=chunks, nli_model=nli_model)
            rec = {
                "rebalance_date": rebalance_date,
                "quarter_label": str(row["quarter_label"]),
                "is_post_cutoff": bool(row["is_post_cutoff"]),
                "ticker": ticker,
                "cik": str(row["cik"]),
                "mode": mode,
                "claim": claim,
                "raw_score": raw_score,
                "parse_status": str(row["parse_status"]),
                "p_entail": float(ver.p_entail),
                "p_neutral": float(ver.p_neutral),
                "p_contradiction": float(ver.p_contradiction),
                "nli_label": str(ver.nli_label),
                "best_chunk_id": str(ver.best_chunk_id),
            }
            cached_by_key[key] = rec
            if cache_fh is not None:
                cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fh.flush()
            rows_out.append(rec)
    finally:
        if cache_fh is not None:
            cache_fh.close()

    return pd.DataFrame(rows_out, columns=NLI_OUTPUT_COLUMNS)


def apply_nli_gate(raw_score: float, nli_label: str, p_entail: float, tau: float) -> float:
    if not np.isfinite(raw_score) or not np.isfinite(p_entail):
        return 0.0
    if str(nli_label).strip().lower() == "entailment" and float(p_entail) >= float(tau):
        return float(raw_score)
    return 0.0


def apply_nli_gate_df(nli_df: pd.DataFrame, tau: float) -> pd.Series:
    if nli_df.empty:
        return pd.Series(dtype=np.float64, name="gated_score")
    score_col = "raw_score" if "raw_score" in nli_df.columns else "score"
    labels = nli_df["nli_label"].astype(str).str.strip().str.lower()
    p_entail = pd.to_numeric(nli_df["p_entail"], errors="coerce").fillna(0.0)
    raw_scores = pd.to_numeric(nli_df[score_col], errors="coerce").fillna(0.0)
    passed = (labels == "entailment") & (p_entail >= float(tau))
    gated = np.where(passed.to_numpy(), raw_scores.to_numpy(dtype=np.float64), 0.0)
    return pd.Series(gated, index=nli_df.index, dtype=np.float64, name="gated_score")
