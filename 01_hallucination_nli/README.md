# Experiment 01: Hallucination & NLI Faithfulness Gate

## Core Question
Does gating RAG-extracted SEC filing signals with a lightweight NLI verifier (**DeBERTa-v3**) measurably reduce signal noise and improve risk-adjusted portfolio returns (Sharpe, max drawdown, turnover) under strict point-in-time conditions?

## 4-Arm Ablation Plan
1. **Quant Only:** Equal-Weight / Value+Quality baseline (no LLM).
2. **Quant + LLM (No RAG):** Frozen LLM scores the stock without retrieved filing chunks.
3. **Quant + RAG (Ungated):** Frozen LLM scores the stock using PIT-retrieved 10-K/10-Q chunks.
4. **Quant + RAG + NLI Gate:** DeBERTa-v3 verifies each LLM claim against the retrieved chunk; ungrounded claims (entailment below threshold) are zeroed out to neutral.

## Tracked Metrics
- **NLP Metrics:** Entailment pass rate, contradiction rate, abstention/fallback rate.
- **Portfolio Metrics:** Annualized return, Sharpe ratio, max drawdown, turnover, net return (after 10 bps transaction cost).

## Planned Files
- `rag_index.py`
- `signal_extractor.py`
- `nli_gate.py`
- `run_ablation.py`
