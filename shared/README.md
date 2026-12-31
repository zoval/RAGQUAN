# Shared Core (`shared/`)

Reusable point-in-time data and quant backtesting utilities used across all 5 experiments.

## Planned Files
- `edgar_loader.py` — Pulls 10-K / 10-Q sections (Item 1A, Item 7) with exact SEC timestamps.
- `prices_loader.py` — Pulls daily adjusted stock prices for the selected universe.
- `backtest.py` — Portfolio construction (Equal-Weight, Value+Quality), 10 bps transaction cost model, and metric reporting (Sharpe, Max Drawdown, Turnover).
