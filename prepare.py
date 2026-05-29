"""
prepare.py — Fixed data pipeline for A-share AutoResearch.

Fetches daily OHLCV via Tencent (web.ifzq.gtimg.cn) with HFQ adjustment,
computes ~60 technical features, caches everything to a single parquet
file. The agent never modifies this file.

Usage:
    python prepare.py                                # full fetch (2014-01-01 → today)
    python prepare.py --start 20140101 --limit 200   # smoke test on N stocks
    python prepare.py --update                       # append days since last fetch

Data source choice
------------------
This is the single most consequential decision in the whole project: the
data source caps what features you can ever compute. The active source
is **Tencent HFQ**, chosen for speed and reliability — at the cost of
several fields that some strategies will want.

Verified matrix (akshare ≥ 1.18, tested 2026-05):

  source                OHLCV | hfq/qfq | real amount | turnover_rate
                                                                        | outstanding_share | PE/PB hist | BJ 920xxx | thr/s | thread-safe | reliability
  --------------------- ------+---------+-------------+-----------------+-------------------+------------+-----------+-------+-------------+-----------
  Tencent (ACTIVE)        ✅    ✅ both    ❌ approx     ❌                  ❌                   ❌            ❌         ~5     ✅            ★★★★★
  Sina (ak.stock_zh_a_daily) ✅ ✅ both    ✅            ✅                  ✅                   ❌            (via spot) ~0.3   ❌ mini-racer ★★★★
  Eastmoney (ak.stock_zh_a_hist) ✅ ✅ both ✅           ✅                  ❌                   sep. endpt   ✅         med    ✅            ★ blocked in CN
  Tushare Pro (paid)      ✅    ✅ both    ✅            ✅                  ✅                   ✅            ✅         high   ✅            paid

Feature unlock — which source you need for each derived feature class:

  ANY source:        OHLCV, all pure-technical (MA, RSI, MACD, BB, ATR,
                     KDJ, vol_*, ret_*), per-stock volume_ratio/amount_ratio
  SINA / EM / Tushare: real amount → cross-section illiq, true Amihud
                       turnover_rate → liquidity factor, retail-vs-inst
                       outstanding_share → real market cap = close_raw × shares
  Tushare / paid:    historical PE / PB / market_cap (value strategies)
                     point-in-time delisted universe (survivorship-bias fix)

Practical guidance:

  - Pure-technical strategies (momentum, vol-timing, MA cross): Tencent
    is fine. You give up nothing meaningful. This is the default.
  - Liquidity / turnover / size strategies: switch to Sina. Cost is
    ~3x slower fetch (~70 min full universe, ProcessPool 4 workers) and
    you have to add the mini-racer workaround. See the Sina template below.
  - Value / quality strategies needing PE/PB or market cap history:
    Tencent and Sina cannot help. Either pay for Tushare Pro (free tier
    has a daily point cap) or skip these strategies for now.
  - BJ 920xxx coverage matters: Sina's spot list includes 920xxx and the
    daily endpoint will fetch them. Tencent doesn't serve them at all.

To switch HFQ↔QFQ in Tencent: change "hfq" → "qfq" in _fetch_tencent_chunk
and the JSON key fallback covers both. To switch source entirely, swap
out _fetch_single_stock — reference templates are below.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FEATURES_PATH = DATA_DIR / "features.parquet"
META_PATH = DATA_DIR / "metadata.json"
RESULTS_DIR = ROOT / "results"
BEST_PATH = RESULTS_DIR / "best.json"
LATEST_PATH = RESULTS_DIR / "latest.json"

START_DATE = "20150101"
# Tencent endpoint (web.ifzq.gtimg.cn) returns plain JSON — no JS decryption,
# no mini-racer, no V8 singleton. Threads are safe and cheap. 12 is generous
# but stable; bump up if you trust your network and Tencent's quota.
MAX_WORKERS = 12
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
HTTP_TIMEOUT = 15
# A-share market opens at 9:30 CST, closes at 15:00 CST
# Futures/after-hours not included in daily data

STAMP_TAX = 0.0005      # sell only, 0.05% since 2024-08-28
COMMISSION = 0.00025    # both sides, 0.025%
MIN_COMMISSION = 5.0    # per trade
SLIPPAGE = 0.0001       # optional


# ─── data fetching ───────────────────────────────────────────────────────────

def _market_prefix(code: str) -> str:
    """Tencent symbol prefix: sh / sz / bj based on A-share code."""
    if code.startswith("6"):
        return "sh"
    if code.startswith(("4", "8")):
        return "bj"
    return "sz"


def _fetch_tencent_chunk(
    sym: str, end_date: str, count: int = 640
) -> list[list] | None:
    """One Tencent fqkline call. Returns up to `count` daily hfq rows ending
    at `end_date` (YYYY-MM-DD). Tencent silently caps at 640 rows per call.

    We use hfq (后复权) not qfq (前复权): hfq prices are raw × cumulative
    adjustment factor (≥ 1), so they never go negative and the daily return
    series is exactly the total return (price + reinvested dividends), which
    is what a backtest actually needs to evaluate.

    To switch to QFQ: change "hfq" → "qfq" below, and "hfqday" → "qfqday".
    Also re-enable the strict OHLC-≤0 filter in `_fetch_single_stock`
    (currently a defensive no-op for hfq).

    Returns the raw rows list, or None on error / no data.
    """
    import requests
    # ADJUSTMENT MODE: "hfq" (active) | "qfq" | "" (raw, no adjustment)
    params = {"param": f"{sym},day,,{end_date},{count},hfq"}
    try:
        r = requests.get(TENCENT_KLINE_URL, params=params, timeout=HTTP_TIMEOUT)
        if r.status_code != 200:
            return None
        payload = r.json()
    except Exception:
        return None
    if payload.get("code") != 0:
        return None
    data = payload.get("data", {}).get(sym, {})
    # Tencent stores adjusted klines under "hfqday" / "qfqday"; raw under "day".
    # Fallback chain handles all three modes without an extra branch.
    rows = data.get("hfqday") or data.get("qfqday") or data.get("day") or []
    return rows or None


# ─── alternative fetchers (reference templates) ──────────────────────────────
#
# Uncomment ONE block below and replace `_fetch_single_stock` with the
# alternative when you need a feature Tencent cannot provide (see matrix in
# the module docstring).
#
# --- Option A: Sina via akshare (recommended upgrade path) -------------------
#
# Unlocks: real `amount` (raw CNY 成交额), `turnover_rate`, `outstanding_share`
#          (→ real market cap = close_raw × outstanding_share), and BJ 920xxx
#          codes that Tencent does not serve.
#
# Cost:    ~3x slower than Tencent (~70 min for full universe on 4 processes).
#          MUST use ProcessPoolExecutor — Sina's adapter loads mini-racer
#          (a V8 binding) which is NOT thread-safe; ThreadPool crashes with
#          `FATAL:address_pool_manager.cc`.
#
# Verified columns (akshare 1.18+):
#   date, open, high, low, close, volume, amount, outstanding_share, turnover
#
# def _fetch_single_stock_sina(code: str, start: str, end: str) -> pd.DataFrame | None:
#     import akshare as ak
#     prefix = "sh" if code.startswith("6") else ("bj" if code.startswith(("4", "8", "92")) else "sz")
#     try:
#         df = ak.stock_zh_a_daily(symbol=f"{prefix}{code}", adjust="hfq",
#                                  start_date=start, end_date=end)
#     except Exception:
#         return None
#     if df is None or df.empty:
#         return None
#     df["date"] = pd.to_datetime(df["date"])
#     df["pct_change"] = df["close"].pct_change() * 100
#     df["turnover_rate"] = df["turnover"] * 100  # Sina returns as decimal
#     df["code"] = code
#     # market_cap requires the raw (un-adjusted) close. Sina hfq endpoint
#     # only returns adjusted close, so refetch raw separately or live with
#     # outstanding_share as a size proxy.
#     cols = ["date", "code", "open", "close", "high", "low",
#             "volume", "amount", "turnover_rate", "outstanding_share",
#             "pct_change"]
#     return df[cols].dropna(subset=["close"])
#
# # Then in fetch_all_daily, swap the pool:
# # from concurrent.futures import ProcessPoolExecutor
# # MAX_WORKERS = 4   # Sina rate-limits beyond this
# # with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool: ...
#
# --- Option B: Eastmoney via akshare -----------------------------------------
#
# Unlocks: everything Sina has + cleaner column names + thread-safe.
# Blocker: frequently blocked from Chinese residential & cloud egress IPs.
#          In our test env (2026-05) both `stock_zh_a_hist` and
#          `stock_zh_a_spot_em` returned `RemoteDisconnected` immediately.
#          Try this first ONLY if you're outside CN.
#
# Verified columns when accessible:
#   日期, 开盘, 收盘, 最高, 最低, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率
#
# def _fetch_single_stock_eastmoney(code: str, start: str, end: str) -> pd.DataFrame | None:
#     import akshare as ak
#     try:
#         df = ak.stock_zh_a_hist(symbol=code, period="daily", adjust="hfq",
#                                 start_date=start, end_date=end)
#     except Exception:
#         return None
#     if df is None or df.empty:
#         return None
#     df = df.rename(columns={
#         "日期": "date", "开盘": "open", "收盘": "close",
#         "最高": "high", "最低": "low", "成交量": "volume",
#         "成交额": "amount", "换手率": "turnover_rate", "涨跌幅": "pct_change",
#     })
#     df["date"] = pd.to_datetime(df["date"])
#     df["code"] = code
#     cols = ["date", "code", "open", "close", "high", "low",
#             "volume", "amount", "turnover_rate", "pct_change"]
#     return df[cols].dropna(subset=["close"])
#
# --- Option C: Tushare Pro (paid, the only full-featured choice) -------------
#
# Unlocks: everything above + historical PE / PB / market_cap, plus a
# point-in-time delisted universe (the only realistic survivorship-bias fix
# without buying Wind / CSMAR).
#
# Cost:    free tier has a daily-points cap (~ tens of thousands of API
#          calls/day at the low tier); paying users get higher limits and
#          access to gated endpoints like `daily_basic` (PE/PB/turnover/mcap).
#          Requires `TUSHARE_TOKEN` env var.
#
# Sketch (not tested in this repo's env — wire it up if you commit):
#
# def _fetch_single_stock_tushare(code: str, start: str, end: str) -> pd.DataFrame | None:
#     import os, tushare as ts
#     pro = ts.pro_api(os.environ["TUSHARE_TOKEN"])
#     suffix = ".SH" if code.startswith("6") else (".BJ" if code.startswith(("4","8","92")) else ".SZ")
#     ts_code = code + suffix
#     # daily prices (hfq via separate adjust factor endpoint)
#     px = pro.daily(ts_code=ts_code, start_date=start, end_date=end)
#     basic = pro.daily_basic(ts_code=ts_code, start_date=start, end_date=end,
#                              fields="ts_code,trade_date,turnover_rate,pe,pb,total_mv,circ_mv")
#     # ... merge px with basic, apply hfq factor from `pro.adj_factor`, rename, etc.


def _fetch_single_stock(code: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch one stock's daily hfq history from Tencent, paginated backwards.

    Tencent caps at ~640 rows per call (~2.5 years of daily). To cover 2014→
    today we walk backwards: start at `end`, grab a chunk, then re-issue with
    the chunk's earliest date as the new end. Stops when chunk start <= `start`
    or a chunk returns no new data.

    Volume is in 手 (100-share lots) → multiplied to shares. Amount is
    approximated as close*volume (Tencent doesn't expose true 成交额) — note
    that for hfq this amount is in adjusted units, not real CNY, so it scales
    with the dividend adjustment factor. Cross-stock liquidity comparisons
    via `illiq` etc. should treat amount as a relative proxy, not absolute.
    turnover_rate is NaN (not in this endpoint).
    """
    sym = f"{_market_prefix(code)}{code}"
    chunks: list[list[list]] = []
    cursor = end
    earliest_seen: str | None = None
    max_calls = 8  # safety: 8 × 640 ≈ 5120 rows ≈ 20 years

    for _ in range(max_calls):
        rows = _fetch_tencent_chunk(sym, cursor)
        if not rows:
            break
        chunks.append(rows)
        chunk_first = rows[0][0]   # earliest date in this chunk
        if earliest_seen == chunk_first:
            break  # no progress backwards, done
        earliest_seen = chunk_first
        if chunk_first <= start:
            break
        # next call ends one day before this chunk's earliest date
        cursor_dt = pd.Timestamp(chunk_first) - pd.Timedelta(days=1)
        cursor = cursor_dt.strftime("%Y-%m-%d")

    if not chunks:
        return None

    # concat (chunks may overlap on boundary; dedupe by date)
    all_rows = [r for c in chunks for r in c]
    df = pd.DataFrame(all_rows).iloc[:, :6]
    df.columns = ["date", "open", "close", "high", "low", "volume"]
    df = df.drop_duplicates(subset=["date"])
    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "close", "high", "low", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["date"] >= pd.Timestamp(start)].sort_values("date").reset_index(drop=True)
    if df.empty:
        return None
    # hfq prices are mathematically guaranteed positive (raw × factor, factor≥1),
    # but keep the guard for defense against any future endpoint glitch.
    bad = (df["open"] <= 0) | (df["close"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0)
    if bad.any():
        df = df[~bad]
    if df.empty:
        return None
    df["volume"] = df["volume"] * 100
    # NOTE: amount is approximated as close*volume because Tencent does not
    # expose true 成交额. Under hfq this is in *adjusted* CNY (scales with the
    # dividend factor), so it is NOT comparable across stocks. Treat it as a
    # per-stock relative proxy only. illiq / volume_ratio inherit this caveat.
    df["amount"] = df["close"] * df["volume"]
    df["pct_change"] = df["close"].pct_change() * 100
    df["code"] = code
    cols = ["date", "code", "open", "close", "high", "low",
            "volume", "amount", "pct_change"]
    return df[cols].dropna(subset=["close"])


def _get_stock_list() -> pd.DataFrame:
    """Get A-share code + name.

    Fundamentals (PE/PB/market cap) are NOT fetched: the only reliable free
    source (Eastmoney) is frequently blocked, and stale fundamentals would
    be more dangerous than absent ones. Strategies that need fundamentals
    should source them separately and join on `code` post-hoc.

    Primary: akshare `stock_info_a_code_name` (SSE+SZSE+BSE official sites) with retries.
    Fallback: Sina `stock_zh_a_spot` (returns all A-share spot quotes, includes code+name).
    """
    import akshare as ak
    last_err = None
    for attempt in range(4):
        try:
            info = ak.stock_info_a_code_name()
            df = pd.DataFrame({
                "code": info["code"].astype(str).values,
                "name": info["name"].values,
            })
            break
        except Exception as e:
            last_err = e
            wait = 3 * (attempt + 1)
            print(f"  stock_info_a_code_name attempt {attempt + 1} failed ({type(e).__name__}); "
                  f"sleeping {wait}s")
            time.sleep(wait)
    else:
        print(f"  primary list failed after retries ({last_err}); falling back to Sina spot")
        spot = ak.stock_zh_a_spot()
        codes = spot["代码"].astype(str).str.replace(r"^(sh|sz|bj)", "", regex=True)
        df = pd.DataFrame({
            "code": codes.values,
            "name": spot["名称"].values,
        })
    df = df[df["code"].str.match(r"^\d{6}$")].reset_index(drop=True)
    return df


def _run_fetch_batch(
    codes: list[str], start_fmt: str, end_fmt: str, workers: int, label: str
) -> tuple[list[pd.DataFrame], list[str]]:
    """Run one parallel fetch pass (threads). Returns (frames, failed_codes)."""
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    t0 = time.time()
    log_every = max(100, len(codes) // 20)
    print(f"  [{label}] {len(codes)} codes, {workers} threads")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch_single_stock, c, start_fmt, end_fmt): c for c in codes}
        for i, fut in enumerate(as_completed(futures)):
            code = futures[fut]
            try:
                result = fut.result()
            except Exception:
                result = None
            if result is not None and not result.empty:
                frames.append(result)
            else:
                failed.append(code)
            if (i + 1) % log_every == 0:
                rate = (i + 1) / (time.time() - t0)
                eta = (len(codes) - i - 1) / max(rate, 1e-9)
                print(f"  [{label}] {i + 1}/{len(codes)} done, {len(failed)} failed, "
                      f"{rate:.1f}/s, eta {eta / 60:.1f} min")
    elapsed = time.time() - t0
    print(f"  [{label}] complete in {elapsed:.0f}s "
          f"({len(codes) - len(failed)} ok, {len(failed)} failed)")
    return frames, failed


def fetch_all_daily(start: str, end: str, stock_info: pd.DataFrame) -> pd.DataFrame:
    """Fetch daily OHLCV for all A-share stocks from Tencent (web.ifzq.gtimg.cn).

    Strategy: aggressive pass-1, then a single conservative retry pass for
    any transient failures. Tencent's quota is generous; rate-limits are rare.
    """
    codes = stock_info["code"].tolist()
    start_fmt = f"{start[:4]}-{start[4:6]}-{start[6:8]}"
    end_fmt = f"{end[:4]}-{end[4:6]}-{end[6:8]}"

    print(f"Fetching daily data for {len(codes)} stocks ({start_fmt} → {end_fmt})...")
    t0 = time.time()
    all_frames: list[pd.DataFrame] = []
    remaining = codes

    # pass 1: full parallelism
    frames, remaining = _run_fetch_batch(
        remaining, start_fmt, end_fmt, MAX_WORKERS, "pass-1"
    )
    all_frames.extend(frames)

    # pass 2: retry failures sequentially after a short cooldown
    if remaining:
        print(f"  cooldown 15s before pass-2 ({len(remaining)} codes remain)")
        time.sleep(15)
        frames, remaining = _run_fetch_batch(
            remaining, start_fmt, end_fmt, max(2, MAX_WORKERS // 4), "pass-2"
        )
        all_frames.extend(frames)

    elapsed = time.time() - t0
    if not all_frames:
        raise RuntimeError(f"All {len(codes)} fetches failed.")
    df = pd.concat(all_frames, ignore_index=True)
    n_ok = df["code"].nunique()
    print(f"Done: {len(df)} rows, {n_ok} stocks, {len(remaining)} permanently failed, "
          f"{elapsed:.0f}s total ({n_ok / max(elapsed, 1):.1f} stocks/s)")
    if remaining[:10]:
        print(f"  first permanently failed codes: {remaining[:10]}")

    return df


# ─── feature engineering ─────────────────────────────────────────────────────

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Compute ~60 technical and derived features from daily OHLCV data.

    All features are computed within each stock group to avoid cross-stock leakage.
    """
    daily = daily.sort_values(["code", "date"]).reset_index(drop=True)
    grouped = daily.groupby("code", group_keys=False)

    # --- price returns ---
    daily["ret_1d"] = grouped["close"].pct_change()
    daily["ret_5d"] = grouped["close"].pct_change(5)
    daily["ret_10d"] = grouped["close"].pct_change(10)
    daily["ret_20d"] = grouped["close"].pct_change(20)
    daily["ret_60d"] = grouped["close"].pct_change(60)

    # --- volatility ---
    daily["vol_20d"] = grouped["ret_1d"].transform(lambda x: x.rolling(20).std())
    daily["vol_60d"] = grouped["ret_1d"].transform(lambda x: x.rolling(60).std())

    # --- moving averages ---
    for w in [5, 10, 20, 60]:
        daily[f"ma_{w}"] = grouped["close"].transform(lambda x: x.rolling(w).mean())
        daily[f"ma_{w}_dev"] = daily["close"] / daily[f"ma_{w}"] - 1.0  # deviation from MA

    # --- MA cross signals (1 = golden cross, -1 = dead cross) ---
    daily["ma_5_20_cross"] = (daily["ma_5"] > daily["ma_20"]).astype(int) * 2 - 1
    daily["ma_10_60_cross"] = (daily["ma_10"] > daily["ma_60"]).astype(int) * 2 - 1

    # --- MACD ---
    ema12 = grouped["close"].transform(lambda x: _ema(x, 12))
    ema26 = grouped["close"].transform(lambda x: _ema(x, 26))
    daily["macd_dif"] = ema12 - ema26
    daily["macd_dea"] = grouped["macd_dif"].transform(lambda x: _ema(x, 9))
    daily["macd_hist"] = (daily["macd_dif"] - daily["macd_dea"]) * 2
    daily["macd_signal"] = (daily["macd_dif"] > daily["macd_dea"]).astype(int)
    daily["macd_divergence"] = daily["macd_dif"] - daily["macd_dea"]

    # --- RSI ---
    delta = grouped["close"].diff()
    daily["_gain"] = delta.clip(lower=0)
    daily["_loss"] = (-delta).clip(lower=0)
    avg_gain = grouped["_gain"].transform(lambda x: x.rolling(14).mean())
    avg_loss = grouped["_loss"].transform(lambda x: x.rolling(14).mean())
    rs = avg_gain / avg_loss.replace(0, np.nan)
    daily["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    daily.drop(columns=["_gain", "_loss"], inplace=True)

    # --- Bollinger Bands ---
    bb_mid = grouped["close"].transform(lambda x: x.rolling(20).mean())
    bb_std = grouped["close"].transform(lambda x: x.rolling(20).std())
    daily["boll_pct_b"] = (daily["close"] - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-12)
    daily["boll_width"] = (4 * bb_std) / (bb_mid + 1e-12)

    # --- ATR ---
    # compute per group to avoid cross-stock leakage on close.shift()
    atr_parts = []
    for _, grp in daily.groupby("code"):
        tr_g = pd.concat([
            grp["high"] - grp["low"],
            (grp["high"] - grp["close"].shift(1)).abs(),
            (grp["low"] - grp["close"].shift(1)).abs(),
        ], axis=1).max(axis=1)
        grp = grp.copy()
        grp["atr_14"] = tr_g.rolling(14).mean()
        grp["atr_pct"] = grp["atr_14"] / grp["close"]
        atr_parts.append(grp[["date", "code", "atr_14", "atr_pct"]])
    atr_df = pd.concat(atr_parts)
    daily = daily.merge(atr_df, on=["date", "code"], how="left")
    # merge rebound `daily`; refresh the groupby handle for subsequent transforms
    grouped = daily.groupby("code", group_keys=False)

    # --- KDJ ---
    low_9 = grouped["low"].transform(lambda x: x.rolling(9).min())
    high_9 = grouped["high"].transform(lambda x: x.rolling(9).max())
    rsv = (daily["close"] - low_9) / (high_9 - low_9 + 1e-12) * 100
    daily["k"] = rsv.groupby(daily["code"]).transform(lambda x: _ema(x, 3))
    daily["d"] = daily.groupby("code")["k"].transform(lambda x: _ema(x, 3))
    daily["j"] = 3 * daily["k"] - 2 * daily["d"]

    # --- OBV ---
    price_dir = np.sign(daily["close"].diff())
    daily["obv"] = (price_dir * daily["volume"]).groupby(daily["code"]).cumsum()
    daily["obv_ma"] = daily.groupby("code")["obv"].transform(lambda x: x.rolling(20).mean())
    daily["obv_signal"] = daily["obv"] - daily["obv_ma"]

    # --- volume features ---
    daily["volume_ratio"] = daily["volume"] / grouped["volume"].transform(lambda x: x.rolling(20).mean())
    daily["amount_ratio"] = daily["amount"] / grouped["amount"].transform(lambda x: x.rolling(20).mean())

    # NOTE: `turnover_rate`, `turnover_diff`, `turnover_ma5`, `mcap_proxy`,
    # `mcap_rank` used to live here. They depended on turnover_rate which
    # Tencent does not expose; with turnover_rate=NaN they were always NaN
    # and gave the agent a false menu. Removed. Wire in a real source if you
    # need them (eastmoney / wind / iFinD).

    # volume-price correlation (10d)
    daily["vp_corr_10"] = (
        grouped.apply(lambda g: g["volume"].rolling(10).corr(g["close"]), include_groups=False)
        .reset_index(level=0, drop=True)
    )

    # --- price path features ---
    daily["high_low_spread"] = (daily["high"] - daily["low"]) / (daily["close"] + 1e-12)
    daily["gap"] = (daily["open"] - daily["close"].shift(1)) / (daily["close"].shift(1) + 1e-12)
    daily["gap"] = daily["gap"].where(daily.groupby("code").cumcount() > 0, np.nan)

    # intraday momentum: (close - open) / (high - low + 1e-12)
    daily["intraday_mom"] = (daily["close"] - daily["open"]) / (daily["high"] - daily["low"] + 1e-12)

    # --- consecutive up/down days ---
    up = (daily["ret_1d"] > 0).astype(int)
    daily["consec_up"] = up.groupby(daily["code"]).transform(
        lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1))
    down = (daily["ret_1d"] < 0).astype(int)
    daily["consec_down"] = down.groupby(daily["code"]).transform(
        lambda x: x * (x.groupby((x != x.shift()).cumsum()).cumcount() + 1))

    # --- relative strength vs market (equal-weight all-stock average) ---
    market_ret = daily.groupby("date")["ret_1d"].transform("mean")
    daily["relative_strength"] = daily["ret_1d"] - market_ret
    daily["rs_5d"] = grouped["relative_strength"].transform(lambda x: x.rolling(5).mean())
    daily["rs_20d"] = grouped["relative_strength"].transform(lambda x: x.rolling(20).mean())

    # --- liquidity (Amihud illiquidity, per-stock relative only) ---
    # WARNING: under hfq, `amount` is adjusted CNY (scales with dividend
    # factor), so illiq is NOT comparable across stocks. Use only for
    # per-stock time-series ranking (e.g., "is THIS stock more illiquid
    # than usual?"), not cross-section. For cross-section liquidity, source
    # raw 成交额 separately.
    daily["illiq"] = (daily["ret_1d"].abs()) / (daily["amount"] + 1e-12) * 1e8
    daily["illiq_20d"] = grouped["illiq"].transform(lambda x: x.rolling(20).mean())

    return daily


# ─── DailyData query class ────────────────────────────────────────────────────

@dataclass
class DailyData:
    """Point-in-time feature access for strategy signal generation.

    Provides methods for the strategy to query features without look-ahead bias.
    Passed to strategy.generate_signals() on each backtest date.

    Usage:
        data = DailyData(df, current_date=pd.Timestamp("2024-01-15"))
        today_features = data.today()          # DataFrame index=code
        past_features  = data.lookback(20)     # DataFrame index=(date, code)
        ts = data.history("000001", "close", 20)  # Series
    """

    _df: pd.DataFrame          # full feature matrix, indexed by (date, code)
    current_date: pd.Timestamp
    _today_cache: pd.DataFrame | None = None

    def __post_init__(self):
        # For a sorted MultiIndex, .levels[0/1] are already unique + sorted.
        # This avoids re-scanning the 11M-row index on every backtest day
        # (the original .get_level_values().unique() was 86% of backtest time).
        idx = self._df.index
        if isinstance(idx, pd.MultiIndex):
            self._all_dates = idx.levels[0]
            self._all_codes = list(idx.levels[1])
        else:
            self._all_dates = pd.Index(sorted(idx.get_level_values("date").unique()))
            self._all_codes = sorted(idx.get_level_values("code").unique())

    @property
    def all_codes(self) -> pd.Index:
        return pd.Index(self._all_codes)

    @property
    def date(self) -> pd.Timestamp:
        return self.current_date

    def today(self) -> pd.DataFrame:
        """All features for the current date, indexed by stock code."""
        if self._today_cache is None:
            try:
                self._today_cache = self._df.xs(self.current_date, level="date")
            except KeyError:
                self._today_cache = pd.DataFrame(columns=self._df.columns)
        return self._today_cache

    def lookback(self, n_days: int) -> pd.DataFrame:
        """Features for past `n_days` (including current date).
        Returns MultiIndex (date, code) DataFrame or empty on missing data.
        """
        dates = self._all_dates
        # find position of current_date in all_dates
        try:
            idx = dates.get_loc(self.current_date)
        except KeyError:
            return pd.DataFrame(columns=self._df.columns).set_index("date", append=True)
        start_idx = max(0, idx - n_days + 1)
        window_dates = dates[start_idx:idx + 1]
        return self._df.loc[pd.IndexSlice[window_dates, :], :]

    def history(self, code: str, field: str, n_days: int) -> pd.Series:
        """Single stock, single field time series for the past n_days."""
        dates = self._all_dates
        try:
            idx = dates.get_loc(self.current_date)
        except KeyError:
            return pd.Series(dtype=float)
        start_idx = max(0, idx - n_days + 1)
        window_dates = dates[start_idx:idx + 1]
        try:
            series = self._df.loc[pd.IndexSlice[window_dates, code], field]
            return series.droplevel("code")
        except KeyError:
            return pd.Series(dtype=float)

    def codes_with_data(self, min_history: int = 20) -> list[str]:
        """Filter to stocks with sufficient history on this date."""
        past = self.lookback(min_history)
        if past.empty:
            return []
        counts = past.groupby("code").size()
        return counts[counts >= min_history].index.tolist()

    def __repr__(self):
        n_stocks = len(self._all_codes)
        n_dates = len(self._all_dates)
        return f"DailyData(date={self.current_date.date()}, stocks={n_stocks}, history={n_dates} days)"


# ─── main pipeline ────────────────────────────────────────────────────────────

def _load_stock_info() -> pd.DataFrame:
    """Load stock list, fetching if not cached."""
    cache = DATA_DIR / "stock_info.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    print("Fetching stock list...")
    info = _get_stock_list()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    info.to_parquet(cache, index=False)
    return info


def full_pipeline(start: str = "20140101", limit: int | None = None):
    """Run the complete data pipeline: fetch → feature engineering → save.

    Args:
        start: YYYYMMDD start date. Default 20140101 so 2015+ has 60d warm-up.
        limit: smoke-test cap on universe size (first N stocks).
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    stock_info = _load_stock_info()
    end = datetime.today().strftime("%Y%m%d")

    if limit:
        stock_info = stock_info.head(limit).reset_index(drop=True)
        print(f"[smoke-test] limiting universe to first {limit} stocks")

    daily = fetch_all_daily(start, end, stock_info)
    daily = daily.drop_duplicates(subset=["date", "code"])

    print("Computing features...")
    daily = compute_features(daily)

    stock_map = stock_info.set_index("code")
    daily["name"] = daily["code"].map(stock_map["name"])

    daily = daily.set_index(["date", "code"]).sort_index()
    print(f"Saving {len(daily)} rows to {FEATURES_PATH}...")
    daily.to_parquet(FEATURES_PATH, compression="zstd", index=True)

    meta = {
        "start_date": str(daily.index.get_level_values("date").min().date()),
        "end_date": str(daily.index.get_level_values("date").max().date()),
        "n_stocks": daily.index.get_level_values("code").nunique(),
        "n_features": len(daily.columns),
        "feature_names": list(daily.columns),
        "last_updated": datetime.now().isoformat(),
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Done. {meta['n_stocks']} stocks, {meta['n_features']} features, "
          f"{meta['start_date']} → {meta['end_date']}")


# Longest rolling window in compute_features is 60 (ma_60, vol_60d, ret_60d).
# Need this many trading days of pre-data so rolling stats on the first new
# row are valid. 90 calendar days ≈ 60 trading days with safety margin for
# holidays / suspensions.
_INCREMENTAL_OVERLAP_DAYS = 90


def incremental_update():
    """Append the latest data to features.parquet without breaking rolling stats.

    The old version computed features on just the net-new days, which left
    every long-window indicator (ma_60, vol_60d, RSI, MACD, ...) NaN on the
    freshly-appended rows. Fix: pull the OHLCV tail of the existing cache,
    concat with newly-fetched OHLCV (which is fetched with enough overlap),
    re-run compute_features on the combined slice, and append only the rows
    strictly newer than the previous last_date.
    """
    if not FEATURES_PATH.exists():
        print("No existing data. Running full pipeline...")
        full_pipeline()
        return

    existing = pd.read_parquet(FEATURES_PATH)
    last_date = existing.index.get_level_values("date").max()
    overlap_cutoff = last_date - timedelta(days=_INCREMENTAL_OVERLAP_DAYS)
    fetch_start = overlap_cutoff.strftime("%Y%m%d")
    end = datetime.today().strftime("%Y%m%d")

    stock_info = _load_stock_info()
    new_raw = fetch_all_daily(fetch_start, end, stock_info)
    if new_raw.empty:
        print("No data returned from fetch.")
        return
    new_raw["date"] = pd.to_datetime(new_raw["date"])

    truly_new_mask = new_raw["date"] > last_date
    if not truly_new_mask.any():
        print(f"No new data after {last_date.date()}.")
        return

    # Pull the raw OHLCV columns from existing for the overlap window so the
    # rolling computation has continuous history. `amount` and `pct_change`
    # are derivable from OHLCV but we already stored them — cheaper to reuse.
    raw_cols = ["open", "close", "high", "low", "volume", "amount", "pct_change"]
    have_cols = [c for c in raw_cols if c in existing.columns]
    overlap_mask = existing.index.get_level_values("date") >= overlap_cutoff
    overlap_tail = existing.loc[overlap_mask, have_cols].reset_index()

    # Combine overlap tail with freshly-fetched. Prefer fresh values where
    # both exist (handles vendor corrections to recent days).
    combined_raw = pd.concat([overlap_tail, new_raw[["date", "code"] + have_cols]],
                             ignore_index=True)
    combined_raw = combined_raw.drop_duplicates(
        subset=["date", "code"], keep="last"
    ).sort_values(["code", "date"]).reset_index(drop=True)

    print(f"Recomputing features on {_INCREMENTAL_OVERLAP_DAYS}d overlap "
          f"+ {truly_new_mask.sum()} new raw rows...")
    recomputed = compute_features(combined_raw)
    stock_map = stock_info.set_index("code")
    recomputed["name"] = recomputed["code"].map(stock_map["name"])

    # Keep only rows strictly newer than the existing cache; these now have
    # valid rolling features because compute_features saw the full window.
    new_rows = recomputed[recomputed["date"] > last_date].copy()
    if new_rows.empty:
        print("Feature recomputation yielded no new rows (unexpected).")
        return
    new_rows = new_rows.set_index(["date", "code"]).sort_index()
    new_rows = new_rows.reindex(columns=existing.columns)

    combined = pd.concat([existing, new_rows]).sort_index()
    combined.to_parquet(FEATURES_PATH, compression="zstd", index=True)
    new_last = new_rows.index.get_level_values("date").max().date()
    print(f"Updated: {len(new_rows):,} new rows appended "
          f"({last_date.date()} → {new_last}).")


def load_features() -> pd.DataFrame:
    """Load the feature matrix from disk."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"{FEATURES_PATH} not found. Run `python prepare.py` first.")
    return pd.read_parquet(FEATURES_PATH)


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A-share data preparation pipeline")
    parser.add_argument("--update", action="store_true",
                        help="Incremental update (last 30 days only)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit universe to first N stocks (smoke test)")
    parser.add_argument("--start", type=str, default="20140101",
                        help="Start date YYYYMMDD (default 20140101)")
    args = parser.parse_args()

    if args.update:
        incremental_update()
    else:
        full_pipeline(start=args.start, limit=args.limit)
