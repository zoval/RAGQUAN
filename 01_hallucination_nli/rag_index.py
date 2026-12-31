from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Protocol

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.config import RebalancePoint, UniverseStock
from shared.edgar_loader import write_parquet_atomic


DEFAULT_RETRIEVAL_QUERY = (
    "Material business risks, revenue growth drivers, margin trends, "
    "liquidity, litigation, and operational outlook"
)

CHUNKS_COLUMNS = [
    "chunk_id",
    "cik",
    "ticker",
    "accession_number",
    "form",
    "filing_date",
    "acceptance_datetime",
    "section",
    "chunk_idx",
    "text",
]

RETRIEVED_CONTEXTS_COLUMNS = [
    "rebalance_date",
    "quarter_label",
    "is_post_cutoff",
    "ticker",
    "cik",
    "rank",
    "chunk_id",
    "accession_number",
    "form",
    "filing_date",
    "acceptance_datetime",
    "section",
    "chunk_idx",
    "similarity",
    "text",
]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    cik: str
    ticker: str
    accession_number: str
    form: str
    filing_date: str
    acceptance_datetime: str
    section: str
    chunk_idx: int
    text: str
    similarity: float


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class BGEEmbedder:
    """Lazy-loading SentenceTransformer wrapper for BAAI/bge-base-en-v1.5."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-base-en-v1.5",
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_id, device=self.device)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("UTC timestamp must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("UTC timestamp must not be empty.")
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_cik(cik: str | int) -> str:
    raw = str(cik).strip()
    if raw.isdigit():
        return raw.zfill(10)
    return raw


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 0) if arr.ndim < 2 else arr
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normalized = arr / safe_norms
    return np.where(norms > 1e-12, normalized, 0.0).astype(np.float32)


def _write_npy_atomic(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.stem}_",
        suffix=".tmp.npy",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def chunk_filings_sections(
    sections_df: pd.DataFrame,
    chunk_size_words: int = 300,
    overlap_words: int = 50,
    min_words: int = 20,
) -> pd.DataFrame:
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < chunk_size_words.")
    if min_words < 0:
        raise ValueError("min_words must be non-negative.")

    if sections_df.empty:
        return pd.DataFrame(columns=CHUNKS_COLUMNS)

    step = chunk_size_words - overlap_words
    rows: list[dict[str, Any]] = []

    for rec in sections_df.to_dict("records"):
        text = str(rec.get("text") or "").strip()
        if not text:
            continue
        words = text.split()
        if len(words) < min_words:
            continue

        cik = _normalize_cik(rec["cik"])
        ticker = str(rec["ticker"]).strip()
        accession_number = str(rec["accession_number"]).strip()
        form = str(rec["form"]).strip()
        filing_date = str(rec["filing_date"]).strip()
        acceptance_datetime = str(rec["acceptance_datetime"]).strip()
        section = str(rec["section"]).strip()

        chunk_idx = 0
        start = 0
        n_words = len(words)
        while start < n_words:
            window = words[start : start + chunk_size_words]
            if start > 0 and len(window) < min_words:
                break
            rows.append(
                {
                    "chunk_id": f"{cik}_{accession_number}_{section}_{chunk_idx}",
                    "cik": cik,
                    "ticker": ticker,
                    "accession_number": accession_number,
                    "form": form,
                    "filing_date": filing_date,
                    "acceptance_datetime": acceptance_datetime,
                    "section": section,
                    "chunk_idx": chunk_idx,
                    "text": " ".join(window),
                }
            )
            if start + chunk_size_words >= n_words:
                break
            chunk_idx += 1
            start += step

    if not rows:
        return pd.DataFrame(columns=CHUNKS_COLUMNS)
    df = pd.DataFrame(rows, columns=CHUNKS_COLUMNS)
    df["chunk_idx"] = df["chunk_idx"].astype(int)
    return df


class PITVectorIndex:
    """In-memory dense cosine index enforcing strict CIK and acceptance-timestamp PIT bounds."""

    def __init__(
        self,
        chunks_df: pd.DataFrame,
        embeddings: np.ndarray,
        embedder: Embedder,
    ) -> None:
        self.embedder = embedder
        self.chunks_df = chunks_df.reset_index(drop=True)
        self.embeddings = _l2_normalize(embeddings) if len(self.chunks_df) > 0 else np.empty((0, 0), dtype=np.float32)

        if len(self.chunks_df) != self.embeddings.shape[0]:
            raise ValueError(
                f"Row count mismatch between chunks_df ({len(self.chunks_df)}) "
                f"and embeddings ({self.embeddings.shape[0]})."
            )

        self._records: list[dict[str, Any]] = []
        self._acceptance_ts = np.empty(len(self.chunks_df), dtype=np.float64)
        cik_groups: dict[str, list[int]] = {}

        for idx, rec in enumerate(self.chunks_df.to_dict("records")):
            cik_norm = _normalize_cik(rec["cik"])
            acc_dt = str(rec["acceptance_datetime"]).strip()
            self._acceptance_ts[idx] = parse_utc(acc_dt).timestamp()
            normalized_rec = {
                "chunk_id": str(rec["chunk_id"]),
                "cik": cik_norm,
                "ticker": str(rec["ticker"]),
                "accession_number": str(rec["accession_number"]),
                "form": str(rec["form"]),
                "filing_date": str(rec["filing_date"]),
                "acceptance_datetime": acc_dt,
                "section": str(rec["section"]),
                "chunk_idx": int(rec["chunk_idx"]),
                "text": str(rec["text"]),
            }
            self._records.append(normalized_rec)
            cik_groups.setdefault(cik_norm, []).append(idx)

        self._cik_to_indices: dict[str, np.ndarray] = {
            cik: np.asarray(indices, dtype=np.int64) for cik, indices in cik_groups.items()
        }
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max_query_cache_size = 128

    @classmethod
    def build(
        cls,
        chunks_df: pd.DataFrame,
        embedder: Embedder,
        cache_dir: Path | str | None = None,
    ) -> PITVectorIndex:
        normalized_df = (
            chunks_df[CHUNKS_COLUMNS].copy().reset_index(drop=True)
            if not chunks_df.empty
            else pd.DataFrame(columns=CHUNKS_COLUMNS)
        )
        if not normalized_df.empty:
            normalized_df["cik"] = normalized_df["cik"].map(_normalize_cik)
            normalized_df["chunk_idx"] = normalized_df["chunk_idx"].astype(int)

        cache_root = Path(cache_dir) if cache_dir is not None else None
        chunks_cache = cache_root / "chunks.parquet" if cache_root is not None else None
        emb_cache = cache_root / "embeddings.npy" if cache_root is not None else None

        if (
            chunks_cache is not None
            and emb_cache is not None
            and chunks_cache.exists()
            and emb_cache.exists()
        ):
            cached_chunks = pd.read_parquet(chunks_cache)
            cached_embs = np.load(emb_cache, allow_pickle=False)
            if (
                len(cached_chunks) == len(normalized_df)
                and cached_embs.shape[0] == len(normalized_df)
                and (
                    len(normalized_df) == 0
                    or cached_chunks["chunk_id"].astype(str).tolist()
                    == normalized_df["chunk_id"].astype(str).tolist()
                )
            ):
                return cls(chunks_df=normalized_df, embeddings=cached_embs, embedder=embedder)

        if normalized_df.empty:
            embeddings = np.empty((0, 0), dtype=np.float32)
        else:
            texts = normalized_df["text"].astype(str).tolist()
            embeddings = _l2_normalize(embedder.encode(texts))

        if cache_root is not None and chunks_cache is not None and emb_cache is not None:
            write_parquet_atomic(normalized_df, chunks_cache)
            _write_npy_atomic(embeddings, emb_cache)

        return cls(chunks_df=normalized_df, embeddings=embeddings, embedder=embedder)

    def _get_query_vector(self, query_text: str) -> np.ndarray | None:
        cached = self._query_cache.get(query_text)
        if cached is not None:
            self._query_cache.move_to_end(query_text)
            return cached

        encoded = _l2_normalize(np.asarray(self.embedder.encode([query_text]), dtype=np.float32))
        if encoded.size == 0:
            return None

        vec = encoded[0]
        if len(self._query_cache) >= self._max_query_cache_size:
            self._query_cache.popitem(last=False)
        self._query_cache[query_text] = vec
        return vec

    def retrieve(
        self,
        cik: str,
        rebalance_datetime_utc: str,
        query_text: str = DEFAULT_RETRIEVAL_QUERY,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0 or not self._records:
            return []

        target_cik = _normalize_cik(cik)
        candidate_indices = self._cik_to_indices.get(target_cik)
        if candidate_indices is None or len(candidate_indices) == 0:
            return []

        rebalance_ts = parse_utc(rebalance_datetime_utc).timestamp()
        pit_mask = self._acceptance_ts[candidate_indices] <= rebalance_ts
        eligible_indices = candidate_indices[pit_mask]
        if len(eligible_indices) == 0:
            return []

        query_vec = self._get_query_vector(query_text)
        if query_vec is None:
            return []
        sims = self.embeddings[eligible_indices] @ query_vec

        ranked = sorted(
            zip(eligible_indices.tolist(), sims.tolist()),
            key=lambda item: (-float(item[1]), -float(self._acceptance_ts[item[0]]), self._records[item[0]]["chunk_id"]),
        )[:top_k]

        results: list[RetrievedChunk] = []
        for idx, sim in ranked:
            rec = self._records[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    cik=rec["cik"],
                    ticker=rec["ticker"],
                    accession_number=rec["accession_number"],
                    form=rec["form"],
                    filing_date=rec["filing_date"],
                    acceptance_datetime=rec["acceptance_datetime"],
                    section=rec["section"],
                    chunk_idx=rec["chunk_idx"],
                    text=rec["text"],
                    similarity=float(sim),
                )
            )
        return results


def retrieve_for_schedule(
    index: PITVectorIndex,
    firm_dates: list[tuple[UniverseStock, RebalancePoint]],
    top_k: int = 5,
    query_text: str = DEFAULT_RETRIEVAL_QUERY,
    cache_path: Path | None = None,
) -> dict[tuple[str, str], list[RetrievedChunk]]:
    contexts_by_key: dict[tuple[str, str], list[RetrievedChunk]] = {}
    cached_df = pd.DataFrame(columns=RETRIEVED_CONTEXTS_COLUMNS)

    target_cache = Path(cache_path) if cache_path is not None else None
    if target_cache is not None and target_cache.exists():
        cached_df = pd.read_parquet(target_cache)
        if not cached_df.empty:
            ordered = cached_df.sort_values(["rebalance_date", "ticker", "rank"], kind="mergesort")
            for rec in ordered.to_dict("records"):
                key = (str(rec["ticker"]), str(rec["rebalance_date"]))
                contexts_by_key.setdefault(key, []).append(
                    RetrievedChunk(
                        chunk_id=str(rec["chunk_id"]),
                        cik=_normalize_cik(rec["cik"]),
                        ticker=str(rec["ticker"]),
                        accession_number=str(rec["accession_number"]),
                        form=str(rec["form"]),
                        filing_date=str(rec["filing_date"]),
                        acceptance_datetime=str(rec["acceptance_datetime"]),
                        section=str(rec["section"]),
                        chunk_idx=int(rec["chunk_idx"]),
                        text=str(rec["text"]),
                        similarity=float(rec["similarity"]),
                    )
                )

    new_rows: list[dict[str, Any]] = []
    for stock, rp in firm_dates:
        r_date_iso = rp.rebalance_date.isoformat()
        key = (stock.ticker, r_date_iso)
        if key in contexts_by_key:
            continue

        retrieved = index.retrieve(
            cik=stock.cik,
            rebalance_datetime_utc=rp.rebalance_datetime_utc,
            query_text=query_text,
            top_k=top_k,
        )
        contexts_by_key[key] = retrieved
        for rank_idx, chunk in enumerate(retrieved, start=1):
            new_rows.append(
                {
                    "rebalance_date": r_date_iso,
                    "quarter_label": rp.quarter_label,
                    "is_post_cutoff": bool(rp.is_post_cutoff),
                    "ticker": stock.ticker,
                    "cik": _normalize_cik(stock.cik),
                    "rank": rank_idx,
                    "chunk_id": chunk.chunk_id,
                    "accession_number": chunk.accession_number,
                    "form": chunk.form,
                    "filing_date": chunk.filing_date,
                    "acceptance_datetime": chunk.acceptance_datetime,
                    "section": chunk.section,
                    "chunk_idx": chunk.chunk_idx,
                    "similarity": float(chunk.similarity),
                    "text": chunk.text,
                }
            )

    if target_cache is not None and (new_rows or not target_cache.exists()):
        if new_rows:
            new_df = pd.DataFrame(new_rows, columns=RETRIEVED_CONTEXTS_COLUMNS)
            combined = (
                pd.concat([cached_df, new_df], ignore_index=True)
                if not cached_df.empty
                else new_df
            )
            combined = combined.drop_duplicates(
                subset=["rebalance_date", "ticker", "chunk_id"],
                keep="last",
            ).sort_values(["rebalance_date", "ticker", "rank"], kind="mergesort").reset_index(drop=True)
        else:
            combined = cached_df
        write_parquet_atomic(combined, target_cache)

    return contexts_by_key
