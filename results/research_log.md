# Research Log

## 2026-05-28 — Project bootstrap & smoke test

### Goal
Validate the autoresearch-a-share scaffold end-to-end on a tiny universe before
committing to the full data fetch.

### Scaffold bugs (initial pass)

Found by reading the code before running:

1. **`prepare.py` RSI** — `gain` / `loss` were local Series accessed via
   `grouped["gain"]` (column lookup). Fixed: assign as `_gain` / `_loss`
   columns, drop after use.
2. **`prepare.py` ATR** — `daily["atr_14"] = ... if "tr" not in dir() else None`
   always evaluated to `None`, then the subsequent merge collided on
   `atr_14_x` / `atr_14_y`. Dropped the dead line.
3. **`prepare.py` stale groupby** — `daily = daily.merge(atr_df, ...)` rebinds
   `daily`, but the existing `grouped` handle stays on the pre-merge frame, so
   later `grouped["relative_strength"]` raised KeyError. Fixed: re-group after
   the merge.
4. **`prepare.py` function name** — `full_pipeline` called `_load_stock_list()`
   which doesn't exist (it's `_load_stock_info`).
5. **`prepare.py` DailyData** — `_all_dates` was a list, `lookback()` called
   `.get_loc()`. Fixed: wrap in `pd.Index` (then later, see perf fix below).
6. **`backtest.py` sell crash** — when a held stock has no row in
   `next_features`, `next_features.loc[code, "open"]` raised KeyError. Fixed:
   guard.

### Network: eastmoney blocked, sina rate-limited, tencent wins

- **eastmoney** (`ak.stock_zh_a_hist`, `ak.stock_zh_a_spot_em`): every call
  returned `Remote end closed connection without response`. Direct curl
  against `82.push2.eastmoney.com/api/qt/clist/get` gave empty replies. Corp
  egress blocks these JSON APIs.
- **sina** (`ak.stock_zh_a_daily`): works, but
  - uses mini-racer (V8) under the hood for JS decryption; V8 is a
    process-wide singleton → **multi-thread crashes** with
    `address_pool_manager.cc: Check failed: !pool->IsInitialized()`.
  - rate-limits after ~1000 cumulative requests per IP, then takes minutes
    to recover.
- **tencent** (`web.ifzq.gtimg.cn/appstock/app/fqkline/get`): plain JSON,
  no JS decryption, no rate-limit issues at 12 threads. **WINNER**. Caveats:
  - caps at 640 rows per call → walk back in chunks for >2.5y history
  - no `amount` / `turnover_rate` → approximate amount as `close × volume`,
    leave `turnover_rate` as NaN

### Data quirk: negative qfq prices

Tencent's qfq (前复权) adjusts historical prices for *future* dividends. For
stocks where cumulative dividends exceed the IPO price (茅台, 五粮液, 长江电力
etc.), the qfq-adjusted close in early years goes **negative**.

- 21,370 rows (0.20% of 11.1M) affected
- 103 stocks; concentrated in 2014–2017
- Dropped at fetch time (`open / close / high / low ≤ 0`)
- Backtest also defensively rejects trades / valuations on non-positive prices

### THE backtest bug — vaporization on limit-down

This one cost me ~hour of debugging because the symptoms didn't match the
cause. The full backtest reported `max_daily_loss = -57.42%` on **2020-02-03**
(post–Spring-Festival COVID gap-down). A 30-stock long-only portfolio
**cannot** lose 57% in one day from market moves alone — limit-down caps
single-day moves at -10% (main) / -20% (ChiNext).

After clean-room replaying the same trade logic in a separate script and
getting -10.4% (the correct number), I diff'd the two and found:

```python
# backtest.py — original
for code in sells:
    if code in holdings and code in next_features.index:
        ...
        if _is_valid_trade("sell", code, row):
            cash += amount - cost
            ...
        del holdings[code]   # ← ALWAYS executes, even when sell failed!
```

The `del holdings[code]` was outside the `_is_valid_trade` branch. On a
limit-down day, ~19 of the planned 30 sells failed to execute (price hit
limit), but the position **was still removed from `holdings`**. Result:
≈ 500K of holdings disappeared without producing any cash. Pure vaporization.

Compounded by the buy phase: after sells, code attempts to deploy
`total_after_sells × weight` into new positions, drawing down what little
cash actually came in.

**Fix**: move `del holdings[code]` inside the success branch. Limit-down /
suspended holdings now correctly stay in `holdings`.

**Impact**: full-universe baseline went from -99.12% (-54%/yr) → -81.50%
(-24%/yr) total return. Max DD -99% → -82%. Win rate 28% → 50%.

### Performance: backtest 20 min → 2.3 min

cProfile on a 47-day backtest showed `DailyData.__post_init__` taking
**33.5s out of 38.8s (86%)** — every iteration was re-scanning the 11M-row
multi-index to recompute unique dates/codes. With pandas 3.0 defaulting
`code` to PyArrow strings, `unique()` paid an extra arrow→numpy conversion
on every call.

**Fix**: for a sorted MultiIndex, `.levels[0]` and `.levels[1]` are already
unique + sorted — O(1), no scan. One line:

```python
if isinstance(idx, pd.MultiIndex):
    self._all_dates = idx.levels[0]
    self._all_codes = list(idx.levels[1])
```

**Impact**: 38.8s → 5.6s on the 47-day run (**6.9× speedup**); full backtest
on 5208 stocks × 1548 days drops from ~20 min to ~2.3 min.

### Final baseline (default strategy, full universe)

```
Period:        2020-01-02 → 2026-05-28
Universe:      5,208 stocks (94% of A-share; 920xxx BJ codes missed by
               my prefix mapping, low priority)
Trading days:  1,548 (6.14 years)
Capital:       ¥1,000,000

Total Return:  -81.50%        (annualized -24.02%)
Sharpe:        -0.99
Max DD:        -81.86%
Calmar:        -0.29
Win Rate:      50.06%
Daily Turn:    138.96%        ← ann ≈ 350×, way over program.md's 500% cap
VaR 95%:       -2.10%
n_trades:      ~37,000
```

The engine is now correct. The strategy is genuinely bad:
- Daily rebalance on a momentum + low-vol composite churns ~140% of capital
  per day. At 0.07% per side, friction alone eats ~50%/yr.
- 2022–2024 was a bear; default's high turnover amplifies losses.
- This is **the baseline the agent should beat**, not a target.

### Known remaining issues

1. **Suspended-stock mark-to-market**: when a held stock has no data on a
   given day, `_holdings_value` skips it (treats as 0). This creates fake
   drawdowns followed by recoveries. Correct: forward-fill the last good
   close.
2. **Last-day artifact**: portfolio_values for the very last trading day
   shows weird behavior (-44% on 2026-05-28 in the current run). Likely
   because `next_date == date` and the mark uses incomplete data. Not
   critical for research but should be cleaned.
3. **PE / PB / turnover_rate are NaN**: tencent endpoint doesn't expose
   these. Strategies needing fundamentals (`value_quality`) get NaN-only
   scores. Fix: add `stock_zh_valuation_baidu` or scrape from cninfo.
4. **Beijing 920xxx codes**: my `_market_prefix` doesn't route 9xxxxx → bj,
   so 316 / 5524 stocks were skipped. Low priority — they're illiquid.

### Files touched

```
prepare.py:
  - rewrote _fetch_single_stock to use tencent + chunked walk-back
  - dropped sina/eastmoney code paths (kept stock_info_a_code_name only)
  - switched ProcessPool → ThreadPool (no V8 contention)
  - 5 bug fixes (RSI / ATR / stale groupby / function name)
  - DailyData performance fix (.levels[0/1] instead of unique())
  - drops OHLC ≤ 0 rows at ingest
  - CLI: --limit, --start

backtest.py:
  - sell-loop vaporization fix (the big one)
  - reject non-positive prices in _is_valid_trade & _holdings_value
  - suspended-stock guard in sell path

scripts/  (new, scratch):
  - profile_backtest.py    cProfile harness
  - diagnose_returns.py    worst-day inspector
  - diagnose_feb3.py       holdings-level reconstruction
  - inspect_feb3_trades.py trade-log audit
  - trace_feb3.py          clean-room replay (this is how I found the bug)
```

### Lessons

- **Profile before optimizing prose.** I almost wrote a paragraph about
  why the backtest "must" be slow on 11M rows; cProfile in 30 seconds
  pinpointed `__post_init__` as 86% of total. One-line fix.
- **Clean-room replay > stepping through.** Couldn't reproduce -57% on
  Feb 3 by reasoning. Wrote a tight 60-line replay that re-implemented the
  algorithm from scratch using the same inputs and got -10%. Then diff'd
  vs `backtest.py` — the bug was indentation.
- **pandas 3.0 + PyArrow strings have nontrivial overhead.** `isin`,
  `unique`, `astype` on arrow strings can each cost ~1s on 11M-row indexes.
  For tight inner loops, prefer `.levels[]` or convert to object dtype.
- **Don't trust adjusted-price feeds blindly.** Tencent qfq goes negative
  for stocks with huge cumulative dividends. Hard-cap at ingest.
- **A-share data infra is its own discipline.** Three vendors, three
  failure modes (egress block / IP rate-limit / V8 thread-unsafety / qfq
  negative / row-cap pagination). Don't underestimate this layer when
  starting a quant project.

---

## Phase 4 — Switch QFQ → HFQ (the right adjustment for backtests)

**Date:** 2026-05-29

### Why HFQ

QFQ (前复权) keeps today's price unchanged and adjusts historical prices
*backward* for every future dividend/split. Two consequences bite a
backtester:

1. **Negative historical prices** — a stock that paid out more in
   cumulative dividends than its IPO price (think 茅台, 五粮液) flips
   negative in the early years. Mathematical artifact, not tradable.
   We hacked around it by dropping non-positive rows, losing years of
   otherwise-useful history.
2. **Returns are dividend-stripped at the ex-date.** A 5% cash dividend
   shows up as a `-5%` open gap in qfq, even though the holder of record
   was made whole. The backtest sees a phantom loss; the limit-down
   guard may even reject the (legitimate) sell.

HFQ (后复权) keeps the IPO price and adjusts everything *forward* by the
cumulative factor (≥ 1, monotone). Prices are guaranteed positive, and
the close-to-close return series equals the **total return** (price
appreciation + reinvested cash dividends). That's exactly the unit you
want a strategy evaluated in.

The Tencent fqkline endpoint exposes both: just swap `param=...,qfq` →
`param=...,hfq` and read `hfqday` instead of `qfqday`. Zero infra cost.

### Side note on `stock_info_a_code_name`

After `rm -rf data` to force a clean refetch, SZSE official API
(`stock_info_sz_name_code` → szse.cn) started returning
`Connection reset by peer` repeatedly — looks like the IP got rate-
limited from earlier exploration. Added 4-retry exponential backoff +
Sina-spot fallback. Sina list is slower (~45 s) but stable.

### Files touched

```
prepare.py:
  - _fetch_tencent_chunk: param hfq, key hfqday (+ docstring update)
  - _fetch_single_stock: docstring noting `amount` is now in adjusted units
  - relaxed the OHLC-≤0 filter to a defensive guard (still in place,
    just shouldn't trigger for hfq)
  - _get_stock_list: 4× retry + Sina-spot fallback for SZSE flakiness
```

### Baseline on hfq

```
Period:        2020-01-02 → 2026-05-28  (1548 days, 6.14y)
Universe:      5,207 stocks, 11.1M rows, 0 non-positive prices
Strategy:      default (low-vol momentum, top-30, daily rebalance)
---
Total Return:   -19.91%
Ann Return:     -3.55%
Sharpe:         -0.36
Max DD:         -31.32%
Calmar:         -0.11
Win Rate:        52.13%
Daily Turn:     125.6%
```

The number is worse than the qfq baseline (-16.4 %), and that's **good
news**: the qfq run was secretly inflated by phantom dividend gains
landing on the wrong side of the limit-check, plus already had survivor
bias from the rows we'd dropped. This is the first honest baseline.

Also note daily turnover of 126 % — the default strategy is thrashing
hard against the program.md constraint (annual < 500 % ≈ 2 %/day). The
strategy code itself needs work; the data and engine are now sound.

### Lessons (continued)

- **HFQ vs QFQ is a backtest-design decision, not a vendor preference.**
  Anyone backtesting Chinese equities with qfq is silently injecting
  dividend-shaped noise into their return series. Once you see it,
  you can't unsee it.
- **Always check that "today's data" can survive a `rm -rf`.** The SZSE
  flakiness only surfaced because the cache was gone. If we'd hit it
  in production six months from now, debugging would have been worse.
  Lesson: bake retries + fallback into every external-list bootstrap.

---

## Phase 5 — Train / Validation / Test split

**Date:** 2026-05-29

### Why now, before any strategy work

The autoresearch loop's optimization signal IS the train-set metric. If
the agent edits `strategy.py` while seeing results on the **full** 6-year
window we used so far, every "improvement" is in-sample. Whatever Calmar
we reach is meaningless until we've checked it on a window the agent
never saw.

This is the cheapest thing we can fix and it dominates everything
downstream. Doing it before strategy iteration is non-negotiable.

### The split

```
warmup  2014-01 → 2016-12  (3y, features only, no trading)
train   2017-01 → 2022-12  (6y, ~1459 days)  — agent iterates here
val     2023-01 → 2024-06  (1.5y, ~358 days) — guardrail
test    2024-07 → 2026-05  (~2y, ~461 days)  — sacred, sealed
```

Train spans 2018 bear → 2019 recovery → 2020 COVID → 2021 bull → 2022
grind down. Diverse regimes; harder to overfit a regime-specific signal.

Val is mid-2023 deflation worry through 2024Q2 weak recovery — different
regime from the train tail, on purpose.

Test is 2024Q3 → present, which includes the Sep-2024 stimulus rally and
the subsequent grind. Held back precisely because the agent could
memorize it if shown.

### Why one holdout, not k-fold or walk-forward

The agent overfits to whatever the optimization signal points at. With
walk-forward, the agent can implicitly tune to "which fold structure
makes my signal look best" — that's still overfitting, just sneakier.
Single holdout is the simplest possible thing that can stop the agent
from cheating, and "simplest possible thing" is exactly what we want at
this stage. Upgrade later only if a working signal exists to protect.

### Mechanics

`backtest.py`:
- `SPLITS` dict at the top of the file makes the windows visible &
  greppable.
- `--split {train,val,test,all}` CLI arg. Default = `train`.
- Per-split files: `best_{split}.json`, `latest_{split}.json`,
  `comparison_{split}.json`. No cross-contamination.
- `--split test`: NEVER auto-promotes. Each call writes a timestamped
  `test_final_<YYYYMMDD_HHMMSS>.json` snapshot. Forces a human in the
  loop for the final number.
- `--split all`: diagnostic side-by-side, never touches `best_*.json`.
- `--start/--end`: still works for ad-hoc windows but skips all
  best-tracking (with a warning if `--split` is also passed).

`program.md`: explicitly forbids iterating on test results. Specifies
the "every 5 train iterations, check val" cadence.

`README.md`: synced — architecture diagram now shows the three
per-split result files, Quick Start lists `--split val/test/all`, and
a new "Train / Validation / Test" table mirrors the one in
`program.md`. Data section also corrected: source is Tencent hfq +
akshare list (with Sina spot fallback), not raw akshare; coverage is
~5,200 stocks from 2014, not ~5,000 from 2015.

### Baselines on the default low-vol momentum strategy

| Metric | train (6y) | val (1.4y) | test (1.8y) |
|---|---:|---:|---:|
| Ann Return | -6.44 % | -6.95 % | -2.15 % |
| Sharpe | -0.51 | -0.72 | -0.24 |
| Max DD | -41.07 % | -17.36 % | -19.77 % |
| Calmar | -0.16 | -0.40 | -0.11 |
| Win Rate | 50.7 % | 52.2 % | 52.3 % |
| Daily Turn | 116.5 % | 124.8 % | 127.3 % |

What this tells us before any iteration:

1. **The strategy is consistently bad** (not bad-on-train, good-on-val
   or vice versa). Good news for methodology — the signal is honestly
   weak, not a regime accident.
2. **Turnover is the same ~120% daily across all three splits.** That's
   structural to the strategy logic, not a data artifact. Job #1 is
   getting that under control before anything else matters; even a
   profitable signal at 120%/day turnover will be eaten by costs.
3. **Train has the deepest drawdown** because it covers 2018 + 2022.
   This is exactly why we put hard regimes in train rather than test.

### Lessons (continued)

- **Set up the holdout before writing the strategy, not after.** Doing
  this in Phase 5 instead of Phase 1 means every result before today
  is contaminated. We don't lose much because no decisions were made on
  those results, but the order is wrong on principle.
- **"test never auto-promotes" is a forcing function, not a
  convenience.** If the agent loop can write `best_test.json` on
  improvement, the agent will optimize against it within ~10 iterations
  no matter what the docstring says. Making test write a timestamped
  snapshot instead of overwriting makes it impossible to do
  hyperparameter-sweep-on-test even by accident.
