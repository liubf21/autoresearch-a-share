# Program — A-Share Strategy Research

## Objective

Discover profitable A-share stock selection strategies that work out-of-sample.
You are an AI agent tasked with modifying `strategy.py` to improve backtest performance.

## Constraints

- **Data**: daily frequency only. The `DailyData` object provides point-in-time features.
- **Execution**: T+1 (signal at day T close → trade at day T+1 open).
- **Universe**: all A-shares with ≥60 days of trading history (no ST, no new IPOs).
- **Positions**: max 30 holdings, long-only, daily rebalance.
- **Costs**: stamp tax 0.05% (sell), commission 0.025% (both), slippage 0.01%.
- **Capital**: 1,000,000 CNY initial, fully invested.
- **Code**: only modify `strategy.py`. Everything else is fixed.

## Optimization Target

Primary: **Calmar Ratio** (annual return / max drawdown)
Secondary: **Sharpe Ratio**
Constraints: annual turnover < 500%, max daily loss < 5%

## Available Features in data.today()

| Category | Fields |
|----------|--------|
| Raw OHLCV | open, close, high, low, volume, amount, pct_change |
| Returns | ret_1d, ret_5d, ret_10d, ret_20d, ret_60d |
| Volatility | vol_20d, vol_60d |
| Moving Averages | ma_5, ma_10, ma_20, ma_60, ma_5_dev, ma_10_dev, ma_20_dev, ma_60_dev |
| MA Cross | ma_5_20_cross, ma_10_60_cross |
| MACD | macd_dif, macd_dea, macd_hist, macd_signal, macd_divergence |
| RSI | rsi_14 |
| Bollinger | boll_pct_b, boll_width |
| ATR | atr_14, atr_pct |
| KDJ | k, d, j |
| OBV | obv, obv_ma, obv_signal |
| Volume | volume_ratio, amount_ratio |
| Price Path | vp_corr_10, high_low_spread, gap, intraday_mom |
| Momentum | consec_up, consec_down, relative_strength, rs_5d, rs_20d |
| Liquidity | illiq, illiq_20d |
| Identity | name |

### Caveats you must respect

- **`amount` and `illiq` are under hfq adjustment** — they scale with the
  cumulative dividend factor and are **not comparable across stocks**.
  Use only as per-stock time-series ranks (e.g. "is THIS stock more
  illiquid than usual?"). For cross-section liquidity scoring, source
  raw 成交额 separately.
- **No fundamentals available** — `pe`, `pb`, `market_cap`, `turnover_rate`
  and anything derived from them are absent from this dataset. The Tencent
  endpoint does not expose them. If your strategy needs fundamentals,
  declare it in your hypothesis and source them from an external feed.

## Train / Validation / Test Discipline

The backtest is split into three windows. **Read this section carefully — it
defines what you are allowed to optimize against.**

| Split | Window | What you may do |
|---|---|---|
| **train** | 2017-01-01 → 2022-12-31 (6y) | Iterate freely. `python backtest.py` defaults to this. `best_train.json` tracks improvements. |
| **val** | 2023-01-01 → 2024-06-30 (1.5y) | Guardrail. Run *occasionally* via `python backtest.py --split val`. If train improves for ≥5 iterations without val improving, **STOP and rethink** — you are overfitting. |
| **test** | 2024-07-01 → end of data (~2y) | **SACRED.** Run once per research phase via `python backtest.py --split test`. Each run writes a timestamped snapshot to `results/test_final_<ts>.json` (never auto-promoted, never overwrites). After running test, you may NOT edit `strategy.py` based on the result. If you do, you have invalidated the test. |

`python backtest.py --split all` runs all three side-by-side for inspection.
It deliberately does NOT touch any `best_*.json`. Use it to sanity-check, not
to drive iteration.

## Your Loop

1. Read this file and `strategy.py`.
2. Form a hypothesis about what might improve the strategy.
3. Edit `strategy.py` — only change the `generate_signals()` function.
4. Run `python backtest.py` (= train) to evaluate.
5. Read `results/comparison_train.json` to see if you improved.
6. If improved → keep changes, update hypothesis. If not → revert, try new idea.
7. **Every 5 iterations**, run `python backtest.py --split val`. Compare the
   train Calmar gain to the val Calmar gain since the last check. If train
   went up ≥0.1 but val went down or flat → you are overfitting. Revert
   recent changes and try a different hypothesis.
8. Save your research log as a short note in `results/research_log.md`.

## Ideas to Explore

- Momentum with volatility timing (scale position size by market regime)
- Mean reversion after extreme moves (A-share retail behavior)
- Sector-neutral factor combinations (industry is in the data)
- Turnover-managed strategies (smooth rebalancing to reduce costs)
- Liquidity-providing strategies (earn the illiquidity premium)
- Calendar effects (month-end, pre-holiday patterns specific to A-shares)
- Combining multiple factors with dynamic weights based on recent factor performance

## Anti-Patterns to Avoid

- Overfitting: if a strategy has >100 parameters, you're probably curve-fitting
- Look-ahead bias: only use data.current_date and earlier
- Survivorship bias: stocks that delisted are still in historical data
- Ignoring costs: high-turnover strategies must overcome 0.1%+ per round trip
