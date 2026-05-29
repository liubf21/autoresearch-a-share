# A-Share AutoResearch

Autonomous quantitative strategy research for Chinese A-shares. An AI agent modifies a single strategy file, runs backtests on a held-out training window, and iteratively discovers profitable trading signals — inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

## How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  program.md │────▶│  AI Agent    │────▶│ strategy.py │
│ (human goal)│     │ (autonomous) │     │ (editable)  │
└─────────────┘     └──────┬───────┘     └──────┬──────┘
                           │                    │
                           │  run backtest      │
                           ▼                    ▼
                  ┌────────────────────┐  ┌─────────────────┐
                  │ results/           │◀─│ backtest.py     │
                  │  best_train.json   │  │ (fixed)         │
                  │  best_val.json     │  │  train window   │
                  │  test_final_*.json │  │  by default     │
                  └────────────────────┘  └─────────────────┘
```

1. **You** write `program.md` with research goals and constraints.
2. **Agent** reads it, modifies `strategy.py`, runs `python backtest.py` (= train split).
3. **Backtest** evaluates under realistic A-share rules (T+1, price limits, costs).
4. **Result** compared against `best_train.json` — if better, promoted; if worse, discarded.
5. **Every 5 iterations** the agent runs `--split val` as a guardrail; if train improves but val doesn't, the agent backs off.
6. **At the end of a research phase**, `--split test` writes a timestamped held-out report. Editing `strategy.py` based on that number invalidates it.

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Download data (~25 min first time; Tencent + akshare fallback)
python prepare.py

# 3. Run backtest on the train window (2017-01 → 2022-12)
python backtest.py

# 4. Sanity check on validation (2023-01 → 2024-06)
python backtest.py --split val

# 5. Diagnostic: all three splits side-by-side (does NOT promote)
python backtest.py --split all

# 6. Final evaluation on the held-out test set (~2y)
python backtest.py --split test

# 7. Let the agent loose
# Point Claude Code / Codex / your agent at this repo,
# tell it to read program.md and follow the train/val/test discipline.
```

## Project Structure

| File | Who Touches It | Purpose |
|------|---------------|---------|
| `program.md` | **Human** | Research direction, constraints, split discipline |
| `strategy.py` | **Agent** | Trading signal generation logic — the only file the agent modifies |
| `prepare.py` | Fixed | Data pipeline: fetch → features → cache |
| `backtest.py` | Fixed | A-share backtesting engine + split runner |
| `results/research_log.md` | **Human** | Phase-by-phase notes on data infra, bugs, methodology |

### Data

- **Source**: Tencent `web.ifzq.gtimg.cn` for daily HFQ klines (paginated for 640-row cap); [akshare](https://github.com/akfamily/akshare) for the A-share code list (with Sina spot fallback when SZSE rate-limits).
- **Adjustment**: **HFQ (后复权)** — not QFQ. HFQ guarantees non-negative prices and produces a true total-return series (dividends reinvested). See `results/research_log.md` Phase 4 for the reasoning.
- **Frequency**: Daily OHLCV + 60+ derived features.
- **Coverage**: All A-shares, 2014–present (~5,200 stocks, ~11M rows). North Exchange `920xxx` codes are not in Tencent and are skipped.
- **Features**: momentum, volatility, moving averages, MACD, RSI, Bollinger Bands, ATR, KDJ, OBV, volume, fundamentals (PE/PB/market cap left as `NaN`).

### Backtest Engine

Realistic A-share market simulation:

- T+1 settlement (signal at day-T close → trade at day-(T+1) open).
- Price-limit filtering: 10 % main board, 20 % ChiNext/STAR, 30 % BJ.
- Stamp tax 0.05 % (sell), commission 0.025 % (both sides), slippage 0.01 %.
- Suspension detection (volume = 0), liquidity filters, position-vaporization guard.
- Metrics: Sharpe, Calmar, MaxDD, Win Rate, VaR, daily/annual turnover.

### Train / Validation / Test

Single-holdout split, enforced by `--split`:

| Split | Window | Purpose |
|---|---|---|
| warmup | 2014-01 → 2016-12 (3y) | Features only; no trading. Lookback for 252-day indicators. |
| **train** | 2017-01 → 2022-12 (6y) | Agent iterates here. `best_train.json` tracks improvements. |
| val | 2023-01 → 2024-06 (1.5y) | Overfitting guardrail. Auto-promotes in `best_val.json`. |
| test | 2024-07 → end of data (~2y) | Sacred. Each run writes `test_final_<timestamp>.json`; never auto-promoted. |

`--split all` runs all three side-by-side without touching any best file.

## License

MIT — use it, fork it, build on it. Let the community find alpha.
