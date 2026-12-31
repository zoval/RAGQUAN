# RAGQUAN — RAG + Quantitative Finance Research Lab

An experimental research repository exploring **Retrieval-Augmented Generation (RAG)** on **SEC EDGAR filings (10-K / 10-Q)** combined with **quantitative equity backtesting**.

All experiments share a single **Point-in-Time (PIT)** data and backtesting foundation in `shared/` to guarantee zero look-ahead bias and apples-to-apples comparisons across runs.

---

## Repository Structure

```text
RAGQUAN/
├── README.md                     # This file: project map, core questions, and main files
├── shared/                       # Reusable PIT data ingestion, SEC parser, and quant backtester
├── 01_hallucination_nli/         # [ACTIVE] Experiment 1: NLI Faithfulness Gating
├── 02_diff_rag/                  # [PLANNED] Experiment 2: Delta / Diff-Based Filing RAG
├── 03_veto_vs_picker/            # [PLANNED] Experiment 3: RAG as Red-Flag Veto vs. Alpha Picker
├── 04_lookahead_audit/           # [PLANNED] Experiment 4: Look-Ahead Bias & Memorization Audit
└── 05_small_model_efficiency/    # [PLANNED] Experiment 5: Small Local LLMs vs. Frontier LLMs
```

---

## Core Questions & Main Files

### `shared/` — Common Foundation
- **Purpose:** Point-in-time SEC EDGAR ingestion, stock price loading, Value+Quality baseline, and transaction-cost-aware backtester (10 bps default).
- **Planned Main Files:**
  - `edgar_loader.py` — Fetches 10-K/10-Q Item 1A (Risk Factors) & Item 7 (MD&A) with exact `acceptanceDateTime`.
  - `prices_loader.py` — Pulls daily adjusted OHLCV returns via `yfinance`.
  - `backtest.py` — Equal-Weight & Value+Quality baselines, Sharpe, Max Drawdown, Turnover, and net-of-fee returns.

---

### 1. `01_hallucination_nli/` — Hallucination & NLI Verification Gate *(Active)*
- **Core Question:** Does gating RAG-extracted SEC filing signals with a lightweight NLI verifier (**DeBERTa-v3**) measurably reduce signal noise and improve risk-adjusted portfolio returns (Sharpe, drawdown, turnover) under strict point-in-time conditions—or do NLP faithfulness gains fail to translate into financial utility?
- **Planned Main Files:**
  - `rag_index.py` — Chunks filings and builds a date-filtered (`filing_date <= rebalance_date`) vector index.
  - `signal_extractor.py` — Prompts a frozen open-weight LLM to output a structured claim + score (`-1` to `+1`).
  - `nli_gate.py` — Runs DeBERTa-v3 NLI (`premise = chunk`, `hypothesis = claim`) to pass or zero-out ungrounded signals.
  - `run_ablation.py` — 4-arm comparison: Quant-only vs. Quant+LLM (no RAG) vs. Quant+RAG vs. Quant+RAG+NLI.

---

### 2. `02_diff_rag/` — Boilerplate & Diff-Based Filing RAG *(Planned)*
- **Core Question:** Because SEC filings are ~80% repeated legal boilerplate, does retrieving only quarter-over-quarter / year-over-year **text diffs** outperform standard full-section RAG?
- **Planned Main Files:**
  - `filing_diff.py` — Computes section-level semantic/text diffs between consecutive filings.
  - `run_diff_ablation.py` — Compares standard RAG vs. diff-only RAG on downstream signal quality and returns.

---

### 3. `03_veto_vs_picker/` — Red-Flag Veto vs. Alpha Picker *(Planned)*
- **Core Question:** Does using RAG purely as a **downside red-flag veto** on top of a Value+Quality quant portfolio beat using RAG as a symmetric buy/sell alpha score?
- **Planned Main Files:**
  - `veto_rules.py` — Translates risk-factor signals into exclusion/down-weight rules.
  - `run_fusion_ablation.py` — Compares symmetric blending vs. asymmetric veto gating.

---

### 4. `04_lookahead_audit/` — Look-Ahead Bias & Memorization Audit *(Planned)*
- **Core Question:** How much of LLM-based trading alpha disappears when tickers/dates are anonymized and strict post-cutoff Point-in-Time splits are enforced?
- **Planned Main Files:**
  - `anonymizer.py` — Masks company names, tickers, and date clues from filing chunks.
  - `run_leakage_audit.py` — Compares pre-cutoff vs. post-cutoff and raw vs. anonymized performance decay.

---

### 5. `05_small_model_efficiency/` — Small Local Models vs. Large LLMs *(Planned)*
- **Core Question:** Can a small 3B–8B open-weight local LLM paired with strong PIT retrieval and NLI gating match a much larger LLM on filing signal extraction at a fraction of the compute cost?
- **Planned Main Files:**
  - `benchmark_models.py` — Evaluates signal agreement, faithfulness rate, latency, and Sharpe across model sizes.
