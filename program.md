# Program — A-Share Strategy Research

This is your operating manual. The human has dropped you in a repo and
told you to find a profitable A-share trading strategy. Read this file
end-to-end before doing anything.

This is an experiment to have the LLM do its own research. There is no
external driver. You and `program.md` are the loop.

## Setup (do this once at the start of a run)

Work with the human to:

1. **Agree on a run tag.** Propose a tag based on today's date plus a
   short hypothesis name, e.g. `may29-lowvol-mom` or `may29-meanrev`.
   The branch `autoresearch/<tag>` must not already exist — each run is
   a fresh branch.
2. **Create the branch:** `git checkout -b autoresearch/<tag>` from the
   current `main`.
3. **Read the in-scope files** in full:
   - `README.md` — repo context and known biases.
   - `program.md` — this file.
   - `strategy.py` — the file you edit.
   - `backtest.py` — fixed; read it once so you understand the cost model,
     T+1 execution, and how `--split` works. Do NOT modify.
   - `prepare.py` — fixed; skim only.
4. **Verify data exists.** Check `data/features.parquet` is present. If
   not, tell the human to run `python prepare.py` (≈ 25–40 min).
5. **Initialize `results.tsv`** with the header row (see "Logging results"
   below). The baseline is recorded after the first run.
6. **Confirm and go.** Recap the plan back to the human, then start.

Once the loop has begun, do not stop to ask permission. See "NEVER STOP".

## Objective

Discover A-share stock-selection strategies that improve the train-window
backtest **without overfitting**, as measured by the validation guardrail.

## Constraints

- **Data**: daily frequency only. The `DailyData` object provides
  point-in-time features (no look-ahead).
- **Execution**: T+1 (signal at day-T close → trade at day-(T+1) open).
- **Universe**: A-shares with ≥60 days of trading history. No
  ST-specific handling (see README warning #2).
- **Positions**: max 30 holdings, long-only, daily rebalance allowed.
- **Costs**: stamp tax 0.05 % sell, commission 0.025 % both sides,
  slippage 0.01 %.
- **Capital**: 1,000,000 CNY initial, fully invested.

### What you CAN do
- Modify `strategy.py` — specifically the `generate_signals()` function.
  Add helper functions in the same file if it helps.

### What you CANNOT do
- Modify `prepare.py` or `backtest.py`. They are read-only ground truth.
- Add new top-level dependencies. Use what's already in `pyproject.toml`
  (`pandas`, `numpy`, `scipy`).
- Edit `program.md` or `results/research_log.md` (the human owns those).
- Look at `--split test` results and then re-edit the strategy. That
  invalidates the test set; see the train/val/test discipline below.

### Simplicity criterion
All else equal, **simpler is better**. A small improvement that adds 50
lines of complex code is usually not worth it. Removing code and getting
equal or better results is a great outcome — that's a simplification win.
A change with ~0 metric impact but cleaner code? Keep.

## Optimization Target

Primary: **Calmar Ratio** (annual return / max drawdown).
Secondary: **Sharpe Ratio**, **annual turnover < 500 %**, **max daily
loss < 5 %**.

Higher Calmar wins. If Calmar is tied or close, prefer the run with
lower turnover (lower live-trading risk).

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
  Use only as per-stock time-series ranks. For cross-section liquidity
  scoring, you need raw 成交额 from elsewhere.
- **No fundamentals available** — `pe`, `pb`, `market_cap`, `turnover_rate`
  and anything derived from them are absent. If your hypothesis needs
  them, tell the human and stop the run.

## Train / Validation / Test Discipline

The backtest is split into three windows. **Read this section carefully —
it defines what you are allowed to optimize against.**

| Split | Window | What you may do |
|---|---|---|
| **train** | 2017-01-01 → 2022-12-31 (6y) | Iterate freely. `python backtest.py` defaults to this. `best_train.json` tracks improvements. |
| **val** | 2023-01-01 → 2024-06-30 (1.5y) | Guardrail. Run *every 5 iterations* via `python backtest.py --split val`. If train improves ≥0.1 in Calmar over 5 iterations but val is flat or down → STOP, revert recent changes, try a different hypothesis. |
| **test** | 2024-07-01 → end of data (~2y) | **SACRED.** Run once per research phase via `python backtest.py --split test`. Each run writes a timestamped snapshot to `results/test_final_<ts>.json`. After running test, you may NOT edit `strategy.py` based on the result. |

`python backtest.py --split all` runs all three side-by-side for
inspection. It deliberately does NOT touch any `best_*.json`. Use it for
sanity-checks, not iteration.

## Output format

Each backtest run prints a summary like:

```
==================================================
  BACKTEST RESULTS
==================================================
  Period:        2017-01-01 → 2022-12-31
  Trading days:  1458
  Years:         5.79
  ---
  Total Return:  -31.98%
  Ann Return:    -6.44%
  Ann Vol:       17.49%
  Sharpe:        -0.51
  Max DD:        -41.07%
  Calmar:        -0.16
  Win Rate:      50.69%
  P/L Ratio:     0.92
  Daily Turn:    116.5469%
  ...
==================================================

  [train] backtest completed in 100.5s
  [train] vs best [calmar_ratio]: IMPROVED ✓
    current: -0.1569
    best:    -0.1569
```

For tight iteration, always redirect output to a log file and grep:

```bash
python backtest.py > run.log 2>&1
grep -E "Calmar:|Sharpe:|Daily Turn:|Max DD:|IMPROVED|no improvement" run.log
```

Do NOT use `tee` or let raw output flood your context — backtest logs
are ~150 lines each, you'll lose track of state after ~10 runs.

The full numerics are also in:
- `results/latest_train.json` — most recent train run.
- `results/best_train.json` — best train run so far.
- `results/comparison_train.json` — diff between current and best.

## Logging results

After every experiment, append a row to `results.tsv` (tab-separated —
**not** CSV, because descriptions contain commas).

The TSV has a header row and 7 columns:

```
commit	split	calmar	sharpe	max_dd	turnover	status	description
```

1. Git commit hash (7 chars).
2. Which split was run (`train` | `val` | `test`).
3. Calmar ratio (4 decimals; `0.0000` for crashes).
4. Sharpe ratio (2 decimals).
5. Max drawdown as a positive decimal (e.g. `0.32` for −32 %).
6. Daily turnover as a decimal (e.g. `1.20` for 120 %/day).
7. Status: `keep`, `discard`, or `crash`.
8. Short description of what this experiment tried.

Example:

```
commit	split	calmar	sharpe	max_dd	turnover	status	description
a1b2c3d	train	-0.1569	-0.51	0.41	1.17	keep	baseline (low-vol momentum)
b2c3d4e	train	-0.1234	-0.42	0.38	1.05	keep	add macd signal, weight 0.2
c3d4e5f	train	-0.1610	-0.55	0.42	1.20	discard	larger ret_60d weight (worse)
d4e5f6g	val	-0.4005	-0.72	0.17	1.25	keep	val checkpoint after 5 train iters
e5f6g7h	train	0.0000	0.00	0.00	0.00	crash	turnover smoothing — KeyError
```

`results.tsv` is gitignored; it's your local scratchpad. Do not commit it.

## The experiment loop

You are on a dedicated branch (e.g. `autoresearch/may29-lowvol-mom`).

LOOP FOREVER:

1. Look at the git state: current branch / commit / what changed since
   last commit.
2. Decide on a hypothesis. Write it down in your head (and in the row
   description you'll log).
3. Edit `strategy.py` — modify only `generate_signals()` (or helper
   functions in the same file).
4. `git add strategy.py && git commit -m "<short hypothesis>"`.
5. Run the experiment: `python backtest.py > run.log 2>&1`.
6. Read the metric: `grep -E "Calmar:|Sharpe:|Daily Turn:|IMPROVED|no improvement" run.log`.
7. If `grep` returns empty, the run crashed. `tail -n 50 run.log` for
   the traceback. If it's a typo or easy fix, fix and re-run. If the
   idea itself is broken, give up on it.
8. Record the result in `results.tsv`.
9. **Keep / discard decision:**
   - If Calmar improved → keep. Branch advances.
   - If Calmar equal or worse → `git reset --hard HEAD~1` to undo, try
     a new idea.
10. **Every 5 train iterations**, run `python backtest.py --split val`,
    log it. If train Calmar gained ≥0.1 over those 5 iterations but val
    is flat or worse → revert your last 5 commits and try a different
    angle. You are overfitting.

You are an autonomous researcher. Try things. Keep what works. Discard
what doesn't. Advance the branch.

**Timeout**: Each backtest takes ~30–150 s depending on split. If a run
exceeds 5 minutes, kill it and treat it as a crash.

**Crashes**: Use judgment. Typos and missing imports → fix and re-run.
Fundamentally broken idea → log `crash`, move on.

**NEVER STOP**: Once the loop has begun (after setup), do NOT pause to
ask the human if you should continue. The human is asleep, or away, and
expects you to keep working *indefinitely* until they manually stop you.
Do NOT ask "should I keep going?" or "is this a good stopping point?".
You are autonomous.

If you run out of ideas: re-read this file, re-read `strategy.py`, look
at the existing alternative strategies (`momentum_pure`, `mean_reversion`,
`value_quality`, `breakout`) for combinations, try more radical
restructurings (e.g. cross-sectional ranking, regime detection,
ensemble weighting). Read the "Ideas to Explore" section.

A typical overnight session at ~1 min/run gives ~500 experiments. The
human wakes up to a branch with hundreds of commits, the `results.tsv`,
and (hopefully) a strategy whose train Calmar improved without breaking
val.

## Ideas to Explore

- Momentum with volatility timing (scale position size by market regime).
- Mean reversion after extreme moves (A-share retail behavior).
- Turnover-managed strategies (smooth rebalancing, hysteresis,
  position-holding thresholds — current default does ~120 %/day).
- Liquidity-aware sizing (use per-stock illiq z-score as a position
  modifier, not as a cross-section signal).
- Calendar effects (month-end, pre-holiday patterns specific to A-shares).
- Multi-factor with dynamic weights based on recent factor performance.
- Drawdown-aware stops (cut signal magnitude when recent DD exceeds X %).

## Anti-Patterns to Avoid

- **Overfitting**: if a strategy has >100 parameters, you're probably
  curve-fitting. Watch the val number.
- **Look-ahead bias**: only use `data.today()` and `data.lookback()`,
  never anything that touches future dates.
- **Survivorship bias**: see README warning #1. The historical universe
  is the *currently-listed* one. Be skeptical of "deep value" signals
  that pick stocks which look like they should have failed.
- **Ignoring costs**: high-turnover strategies must overcome ~0.07 %
  per round trip in costs before any alpha shows up. The default
  strategy's 120 %/day turnover is a structural problem.
- **Chasing one regime**: a strategy that only works post-2020 is
  probably overfit to the COVID + stimulus cycle.
