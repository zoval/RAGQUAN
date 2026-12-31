from __future__ import annotations

from contextlib import nullcontext
from datetime import date
import importlib
import json
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pandas as pd
import pytest

from shared.config import ExperimentConfig, RebalancePoint, UniverseStock
from shared.edgar_loader import compute_pit_fundamentals
from shared.prices_loader import build_rebalance_schedule
from tests.conftest import DeterministicEmbedder

rag_index = importlib.import_module("01_hallucination_nli.rag_index")
signal_extractor = importlib.import_module("01_hallucination_nli.signal_extractor")
nli_gate = importlib.import_module("01_hallucination_nli.nli_gate")
run_ablation = importlib.import_module("01_hallucination_nli.run_ablation")


def test_pit_vector_index_hard_cik_and_same_day_timestamp_filter(
    deterministic_embedder: DeterministicEmbedder,
    tmp_path: Path,
) -> None:
    sections_df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "ticker": "AAPL",
                "accession_number": "0000320193-24-000001",
                "form": "10-K",
                "filing_date": "2024-02-01",
                "report_date": "2023-12-31",
                "acceptance_datetime": "2024-02-01T21:00:00Z",
                "section": "item_7",
                "raw_section_label": "Item 7",
                "text": " ".join(["revenue growth services margin expansion liquidity"] * 6),
            },
            {
                "cik": "0000320193",
                "ticker": "AAPL",
                "accession_number": "0000320193-24-000002",
                "form": "10-Q",
                "filing_date": "2024-04-01",
                "report_date": "2024-03-31",
                "acceptance_datetime": "2024-04-01T16:30:00Z",
                "section": "item_7",
                "raw_section_label": "Item 2",
                "text": " ".join(["same day afternoon filing liquidity catalyst"] * 6),
            },
            {
                "cik": "0000789019",
                "ticker": "MSFT",
                "accession_number": "0000789019-24-000001",
                "form": "10-K",
                "filing_date": "2024-01-15",
                "report_date": "2023-12-31",
                "acceptance_datetime": "2024-01-15T12:00:00Z",
                "section": "item_7",
                "raw_section_label": "Item 7",
                "text": " ".join(["cloud margin expansion liquidity outlook"] * 6),
            },
        ]
    )

    chunks_df = rag_index.chunk_filings_sections(sections_df, chunk_size_words=40, overlap_words=10, min_words=10)
    index = rag_index.PITVectorIndex.build(chunks_df, deterministic_embedder, cache_dir=tmp_path / "idx_cache")

    # At 2024-04-01T00:00:00Z, AAPL same-day 16:30:00Z chunk and MSFT CIK must both be excluded.
    hits_before = index.retrieve(
        cik="0000320193",
        rebalance_datetime_utc="2024-04-01T00:00:00Z",
        query_text="same day afternoon filing liquidity catalyst",
        top_k=5,
    )
    assert len(hits_before) >= 1
    assert all(h.cik == "0000320193" for h in hits_before)
    assert all(h.accession_number == "0000320193-24-000001" for h in hits_before)

    # At 2024-04-01T16:30:00Z, the same-day filing becomes eligible.
    hits_after = index.retrieve(
        cik="0000320193",
        rebalance_datetime_utc="2024-04-01T16:30:00Z",
        query_text="same day afternoon filing liquidity catalyst",
        top_k=5,
    )
    assert any(h.accession_number == "0000320193-24-000002" for h in hits_after)

    # Prior to any filing for AAPL, return empty list.
    hits_empty = index.retrieve(
        cik="0000320193",
        rebalance_datetime_utc="2024-01-02T00:00:00Z",
        top_k=5,
    )
    assert hits_empty == []


def test_pit_vector_index_query_cache_and_schedule_resume(tmp_path: Path) -> None:
    class CountingEmbedder(DeterministicEmbedder):
        def __init__(self, dim: int = 16) -> None:
            super().__init__(dim=dim)
            self.encode_calls: list[list[str]] = []

        def encode(self, texts: list[str]) -> np.ndarray:
            self.encode_calls.append(list(texts))
            return super().encode(texts)

    embedder = CountingEmbedder(dim=16)
    sections_df = pd.DataFrame(
        [
            {
                "cik": "0000320193",
                "ticker": "AAPL",
                "accession_number": "0000320193-24-000001",
                "form": "10-K",
                "filing_date": "2024-02-01",
                "report_date": "2023-12-31",
                "acceptance_datetime": "2024-02-01T21:00:00Z",
                "section": "item_7",
                "raw_section_label": "Item 7",
                "text": " ".join(["revenue growth services margin expansion liquidity"] * 6),
            },
            {
                "cik": "0000789019",
                "ticker": "MSFT",
                "accession_number": "0000789019-24-000001",
                "form": "10-K",
                "filing_date": "2024-01-15",
                "report_date": "2023-12-31",
                "acceptance_datetime": "2024-01-15T12:00:00Z",
                "section": "item_7",
                "raw_section_label": "Item 7",
                "text": " ".join(["cloud margin expansion liquidity outlook"] * 6),
            },
        ]
    )
    chunks_df = rag_index.chunk_filings_sections(sections_df, chunk_size_words=40, overlap_words=10, min_words=10)
    index = rag_index.PITVectorIndex.build(chunks_df, embedder)
    assert len(embedder.encode_calls) == 1

    stock_a = UniverseStock("AAPL", "AAPL", "0000320193", "Apple Inc.", "Information Technology", True, False)
    stock_b = UniverseStock("MSFT", "MSFT", "0000789019", "Microsoft Corp", "Information Technology", True, False)
    rp1 = RebalancePoint("2024Q2", date(2024, 4, 1), date(2024, 4, 1), "2024-04-01T00:00:00Z", False)
    rp2 = RebalancePoint("2024Q3", date(2024, 7, 1), date(2024, 7, 1), "2024-07-01T00:00:00Z", False)

    cache_file = tmp_path / "retrieved_contexts.parquet"
    first = rag_index.retrieve_for_schedule(
        index=index,
        firm_dates=[(stock_a, rp1), (stock_b, rp1)],
        top_k=2,
        query_text="margin expansion liquidity",
        cache_path=cache_file,
    )
    assert set(first.keys()) == {("AAPL", "2024-04-01"), ("MSFT", "2024-04-01")}
    # Constant query across both firms encodes query text exactly once.
    assert len(embedder.encode_calls) == 2
    assert embedder.encode_calls[1] == ["margin expansion liquidity"]

    # Second call with expanded firm_dates loads cached rp1 keys from Parquet and only queries rp2.
    second = rag_index.retrieve_for_schedule(
        index=index,
        firm_dates=[(stock_a, rp1), (stock_b, rp1), (stock_a, rp2)],
        top_k=2,
        query_text="margin expansion liquidity",
        cache_path=cache_file,
    )
    assert set(second.keys()) == {
        ("AAPL", "2024-04-01"),
        ("MSFT", "2024-04-01"),
        ("AAPL", "2024-07-01"),
    }
    assert len(embedder.encode_calls) == 2


def test_signal_extractor_parsing_fallback_resume_and_no_context(tmp_path: Path) -> None:
    ok_raw = '```json\n{"claim": "Operating margins rose 180 bps year over year.", "score": 0.5}\n```'
    parsed_ok = signal_extractor.parse_signal_response(ok_raw)
    assert parsed_ok.parse_status == "ok"
    assert parsed_ok.score == pytest.approx(0.5)
    assert parsed_ok.claim == "Operating margins rose 180 bps year over year."

    for bad_raw in ("not json at all", '{"claim": "", "score": 0.5}', '{"claim": "Valid", "score": 0.7}'):
        parsed_bad = signal_extractor.parse_signal_response(bad_raw)
        assert parsed_bad.parse_status == "fallback"
        assert parsed_bad.claim == ""
        assert parsed_bad.score == 0.0

    stock_a = UniverseStock("AAPL", "AAPL", "0000320193", "Apple Inc.", "Information Technology", True, False)
    stock_b = UniverseStock("MSFT", "MSFT", "0000789019", "Microsoft Corp", "Information Technology", True, False)
    rp = RebalancePoint("2024Q2", date(2024, 4, 1), date(2024, 4, 1), "2024-04-01T00:00:00Z", False)

    chunk_a = rag_index.RetrievedChunk(
        chunk_id="0000320193_acc1_item_7_0",
        cik="0000320193",
        ticker="AAPL",
        accession_number="acc1",
        form="10-K",
        filing_date="2024-02-01",
        acceptance_datetime="2024-02-01T16:30:00Z",
        section="item_7",
        chunk_idx=0,
        text="Revenue grew 10 percent on services expansion.",
        similarity=0.9,
    )
    contexts = {("AAPL", "2024-04-01"): [chunk_a], ("MSFT", "2024-04-01"): []}

    # Seed cache with one valid line and one truncated trailing line to test resume integrity.
    cache_jsonl = tmp_path / "signals_rag.jsonl"
    cached_rec = {
        "rebalance_date": "2024-04-01",
        "quarter_label": "2024Q2",
        "is_post_cutoff": False,
        "ticker": "AAPL",
        "cik": "0000320193",
        "mode": "rag",
        "claim": "Services grew 10 percent.",
        "score": 0.5,
        "parse_status": "ok",
        "retrieved_chunk_ids": '["0000320193_acc1_item_7_0"]',
    }
    cache_jsonl.write_text(json.dumps(cached_rec) + "\n{\"rebalance_date\": \"2024-04-01\", \"tic", encoding="utf-8")

    calls: list[str] = []

    class CountingLLM:
        def generate(self, prompt: str) -> str:
            calls.append(prompt)
            return '{"claim": "Should not be called", "score": 1.0}'

    # AAPL comes from JSONL cache; MSFT has empty context in rag mode and abstains without calling LLM.
    df_rag = signal_extractor.extract_signals(
        firm_dates=[(stock_a, rp), (stock_b, rp)],
        contexts_by_key=contexts,
        llm_client=CountingLLM(),
        mode="rag",
        cache_path=cache_jsonl,
    )
    assert calls == []
    assert len(df_rag) == 2
    assert df_rag.loc[df_rag["ticker"] == "AAPL", "score"].iloc[0] == pytest.approx(0.5)
    msft_row = df_rag.loc[df_rag["ticker"] == "MSFT"].iloc[0]
    assert msft_row["score"] == 0.0
    assert msft_row["parse_status"] == "no_context"


def test_nli_gate_dynamic_id2label_and_tau_sweep() -> None:
    # Verify non-standard id2label ordering maps logits to canonical labels accurately.
    parsed_map = nli_gate._parse_id2label_map({0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"})
    assert parsed_map == {0: "contradiction", 1: "entailment", 2: "neutral"}

    class FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def __getitem__(self, idx: int) -> FakeTensor:
            return FakeTensor(self.arr[idx])

        def float(self) -> FakeTensor:
            return self

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def tolist(self) -> list[float]:
            return self.arr.tolist()

        def to(self, device: Any) -> FakeTensor:
            return self

    class FakeTorch:
        @staticmethod
        def no_grad() -> Any:
            return nullcontext()

        @staticmethod
        def softmax(tensor: FakeTensor, dim: int = -1) -> FakeTensor:
            exps = np.exp(tensor.arr - np.max(tensor.arr))
            return FakeTensor(exps / np.sum(exps))

    class FakeModelOutput:
        def __init__(self, logits: FakeTensor) -> None:
            self.logits = logits

    class FakeHFModel:
        def __call__(self, **kwargs: Any) -> FakeModelOutput:
            # Index 1 corresponds to ENTAILMENT per parsed_map above.
            return FakeModelOutput(logits=FakeTensor(np.array([[0.1, 3.0, 0.2]], dtype=np.float32)))

    class FakeTokenizer:
        def __call__(self, premise: str, hypothesis: str, **kwargs: Any) -> dict[str, FakeTensor]:
            return {"input_ids": FakeTensor(np.array([[1, 2]]))}

    deberta = nli_gate.DeBERTaNLIModel(device="cpu")
    deberta._torch = FakeTorch()
    deberta._tokenizer = FakeTokenizer()
    deberta._model = FakeHFModel()
    deberta._index_to_label = parsed_map

    probs = deberta.predict_proba("Revenue rose 10%.", "Revenue increased.")
    assert probs["entailment"] > 0.85
    assert sum(probs.values()) == pytest.approx(1.0)

    # Verify gating rule across all 5 tau thresholds.
    assert nli_gate.apply_nli_gate(1.0, "entailment", 0.80, tau=0.70) == pytest.approx(1.0)
    assert nli_gate.apply_nli_gate(1.0, "entailment", 0.80, tau=0.85) == 0.0
    assert nli_gate.apply_nli_gate(1.0, "neutral", 0.90, tau=0.30) == 0.0
    assert nli_gate.apply_nli_gate(-1.0, "contradiction", 0.90, tau=0.30) == 0.0

    nli_df = pd.DataFrame(
        [
            {"raw_score": 1.0, "nli_label": "entailment", "p_entail": 0.88},
            {"raw_score": -0.5, "nli_label": "entailment", "p_entail": 0.55},
            {"raw_score": 0.5, "nli_label": "neutral", "p_entail": 0.92},
        ]
    )
    tau_grid = (0.30, 0.50, 0.70, 0.85, 0.95)
    pass_counts = [int((nli_gate.apply_nli_gate_df(nli_df, tau) != 0.0).sum()) for tau in tau_grid]
    assert pass_counts == [2, 2, 1, 1, 0]


def test_run_ablation_pipeline_end_to_end_4stock_4quarter(
    sample_universe: list[UniverseStock],
    synthetic_prices_df: pd.DataFrame,
    synthetic_company_facts: dict[str, dict[str, Any]],
    deterministic_embedder: DeterministicEmbedder,
    tmp_path: Path,
) -> None:
    schedule = build_rebalance_schedule(
        trading_dates=synthetic_prices_df["date"].unique().tolist(),
        start_quarter="2024Q1",
        end_quarter="2024Q4",
    )
    assert len(schedule) == 4
    assert any(not rp.is_post_cutoff for rp in schedule)
    assert any(rp.is_post_cutoff for rp in schedule)

    rebalance_dates = [rp.rebalance_date for rp in schedule]
    fundamentals_df = compute_pit_fundamentals(
        company_facts_by_cik=synthetic_company_facts,
        rebalance_dates=rebalance_dates,
        prices_df=synthetic_prices_df,
        universe=sample_universe,
    )

    sections_rows = []
    for stock in sample_universe:
        sections_rows.append(
            {
                "cik": stock.cik,
                "ticker": stock.ticker,
                "accession_number": f"{stock.cik}-23-000001",
                "form": "10-K",
                "filing_date": "2023-11-20",
                "report_date": "2023-09-30",
                "acceptance_datetime": "2023-11-20T16:30:00Z",
                "section": "item_7",
                "raw_section_label": "Item 7",
                "text": " ".join([f"{stock.ticker} revenue grew strongly with expanding operating margins."] * 5),
            }
        )
    sections_df = pd.DataFrame(sections_rows)
    chunks_df = rag_index.chunk_filings_sections(sections_df, chunk_size_words=30, overlap_words=5, min_words=10)
    index = rag_index.PITVectorIndex.build(chunks_df, deterministic_embedder)

    firm_dates = [(stock, rp) for rp in schedule for stock in sample_universe]
    contexts_by_key = rag_index.retrieve_for_schedule(index, firm_dates, top_k=3)

    class SyntheticLLM:
        def generate(self, prompt: str) -> str:
            if "SEC Filing Excerpts:" in prompt:
                return json.dumps({"claim": "Revenue grew strongly with expanding operating margins.", "score": 0.5})
            return json.dumps({"claim": "Unverified guidance forecast.", "score": 1.0})

    class SyntheticNLI:
        def predict_proba(self, premise: str, hypothesis: str) -> dict[str, float]:
            if "expanding operating margins" in hypothesis:
                return {"entailment": 0.90, "neutral": 0.08, "contradiction": 0.02}
            return {"entailment": 0.15, "neutral": 0.75, "contradiction": 0.10}

    llm = SyntheticLLM()
    nli_model = SyntheticNLI()

    no_ret_signals = signal_extractor.extract_signals(firm_dates, contexts_by_key, llm, mode="no_retrieval")
    rag_signals = signal_extractor.extract_signals(firm_dates, contexts_by_key, llm, mode="rag")

    no_ret_nli = nli_gate.verify_nli_batch(no_ret_signals, contexts_by_key, nli_model)
    rag_nli = nli_gate.verify_nli_batch(rag_signals, contexts_by_key, nli_model)

    cfg = ExperimentConfig(
        universe_preset="dow30",
        start_quarter="2024Q1",
        end_quarter="2024Q4",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    out_dir = tmp_path / "ablation_out"
    outputs = run_ablation.run_ablation_pipeline(
        prices_df=synthetic_prices_df,
        fundamentals_df=fundamentals_df,
        schedule=schedule,
        no_retrieval_nli_df=no_ret_nli,
        rag_nli_df=rag_nli,
        config=cfg,
        cost_bps_list=(10.0, 20.0),
        n_boot=50,
        output_dir=out_dir,
    )

    summary = outputs.ablation_summary
    expected_arms = {
        "equal_weight",
        "quant_only",
        "quant_llm_no_retrieval",
        "quant_rag_ungated",
        "quant_rag_nli_tau_0.30",
        "quant_rag_nli_tau_0.50",
        "quant_rag_nli_tau_0.70",
        "quant_rag_nli_tau_0.85",
        "quant_rag_nli_tau_0.95",
    }
    assert set(summary["arm"].unique()) == expected_arms
    assert set(summary["cost_bps"].unique()) == {10.0, 20.0}
    assert len(summary) == 18

    # tau=0.95 rejects p_entail=0.90, reducing gated scores to 0.0 (matching quant_only returns).
    ret_quant = outputs.arm_returns["quant_only@10bps"]
    ret_tau95 = outputs.arm_returns["quant_rag_nli_tau_0.95@10bps"]
    np.testing.assert_allclose(ret_tau95.to_numpy(), ret_quant.to_numpy(), atol=1e-12)

    regime = outputs.regime_split_summary
    assert set(regime["regime"].unique()) == {"pre_cutoff", "post_cutoff"}
    assert len(regime) == 36
    assert (regime["n_days"] > 0).all()

    rq3 = outputs.rq3_comparison
    assert rq3["n_paired"] == 16
    assert rq3["no_retrieval_failure_rate"] == pytest.approx(1.0)
    assert rq3["rag_failure_rate"] == pytest.approx(0.0)
    assert rq3["mcnemar"]["p_value"] < 0.001
    assert rq3["two_proportion_z"]["p_value"] < 0.001
    assert set(rq3["per_tau"].keys()) == {"0.30", "0.50", "0.70", "0.85", "0.95"}
    assert "pre_cutoff" in rq3["by_regime"]
    assert "post_cutoff" in rq3["by_regime"]

    assert (out_dir / "ablation_summary.csv").exists()
    assert (out_dir / "ablation_summary.parquet").exists()
    assert (out_dir / "regime_split_summary.csv").exists()
    assert (out_dir / "rq3_hallucination_comparison.json").exists()


def test_colab_notebook_nbformat_valid(repo_root: Path) -> None:
    nb_path = repo_root / "notebooks" / "colab_gpu_runner.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert nb.nbformat == 4
    assert len(nb.cells) >= 8
