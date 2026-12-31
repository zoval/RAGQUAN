# Third-Party Licenses and Attributions

This project uses open-weight models, open-source Python packages, public regulatory filings, and published statistical methodologies. Their respective licenses and citations are listed below.

## 1. Open-Weight Models

- **`Qwen/Qwen2.5-7B-Instruct`**
  - License: Apache License 2.0 (`Apache-2.0`)
  - Provider: Qwen Team, Alibaba Cloud (2024)
  - Source: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct

- **`BAAI/bge-base-en-v1.5`**
  - License: MIT License (`MIT`)
  - Provider: Beijing Academy of Artificial Intelligence (BAAI)
  - Citation: Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597.
  - Source: https://huggingface.co/BAAI/bge-base-en-v1.5

- **`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`**
  - License: MIT License (`MIT`)
  - Provider: Moritz Laurer (fine-tuned on MNLI, FEVER, ANLI, LingNLI, WANLI; built on Microsoft DeBERTa-v3-large, MIT License)
  - Citation: Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024). Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI. *Political Analysis*, 32(1), 84-100.
  - Source: https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli

## 2. Python Packages

| Package | License | Role in Repository |
|---|---|---|
| `numpy` | BSD-3-Clause | Numerical arrays and linear algebra |
| `pandas` | BSD-3-Clause | Time-series and cross-sectional tables |
| `scipy` | BSD-3-Clause | Statistical distributions and hypothesis tests |
| `pyarrow` | Apache-2.0 | Atomic Parquet serialization |
| `requests` | Apache-2.0 | Rate-limited SEC EDGAR HTTP client |
| `beautifulsoup4` | MIT | SEC HTML and iXBRL stripping |
| `yfinance` | Apache-2.0 | Daily adjusted equity price ingestion |
| `nbformat` | BSD-3-Clause | Colab Jupyter notebook validation |
| `pytest` | MIT | Offline unit and integration test runner |
| `torch` | BSD-3-Clause | Tensor compute and GPU model execution |
| `transformers` | Apache-2.0 | Qwen2.5-7B-Instruct and DeBERTa-v3-large inference |
| `sentence-transformers` | Apache-2.0 | BGE-base dense embedding inference |
| `accelerate` | Apache-2.0 | Device placement and quantized model loading |
| `bitsandbytes` | MIT | 4-bit NF4 LLM quantization on Colab GPUs |
| `sentencepiece` | Apache-2.0 | DeBERTa-v3 tokenizer runtime |
| `protobuf` | BSD-3-Clause | Tokenizer and model serialization support |

## 3. Data Sources

- **SEC EDGAR Public Filings and XBRL Company Facts (`data.sec.gov`, `www.sec.gov`):**
  Public U.S. Securities and Exchange Commission disclosures (Form 10-K, Form 10-Q, and XBRL Company Facts) are U.S. government public-domain records accessed under SEC EDGAR fair-access guidelines (`User-Agent` header identification and <= 10 requests/second ceiling).
- **Yahoo Finance Market Data via `yfinance`:**
  Daily adjusted close equity series retrieved via `yfinance` (Apache-2.0) strictly for academic research and backtesting reproducibility.

## 4. Statistical and Methodological References

- **Lo (2002) Autocorrelation-Adjusted Sharpe Standard Errors:**
  Lo, A. W. (2002). The Statistics of Sharpe Ratios. *Financial Analysts Journal*, 58(4), 36-52.
- **Ledoit & Wolf (2008) Circular Block Bootstrap Sharpe Difference Test:**
  Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850-859.
- **Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio:**
  Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94-107.
- **McNemar (1947) Paired Nominal Proportions Test:**
  McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.
- **Kong et al. (2026) Survivorship and LLM Financial Backtesting Methodology:**
  Kong, Y., et al. (2026). Reference framework for documenting survivorship bias in contemporary static constituent universes and evaluating LLM-extracted filing signals under point-in-time controls.
