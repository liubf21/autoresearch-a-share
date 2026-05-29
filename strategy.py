"""
strategy.py — Signal generation for A-share AutoResearch.

This is the ONLY file the AI agent modifies. Keep the function signature
stable so backtest.py can call it reliably.

Interface:
    def generate_signals(data: DailyData) -> pd.Series

    data.today()       → DataFrame of all features for current date
    data.lookback(n)   → MultiIndex DataFrame of past n days
    data.history(code, field, n) → Series of one stock, one field
    data.codes_with_data(n) → list of codes with >= n days of history
    data.date          → current backtest date

    Return: pd.Series(index=stock_code, values=target weight)
        Positive = long, larger = bigger position. Backtest normalizes to sum=1.

Built-in examples below. The agent can modify generate_signals() to test
new ideas, or write entirely new functions and call them from generate_signals().
"""

import numpy as np
import pandas as pd

# Your imports here — keep to standard lib + pandas + numpy + scipy
# Avoid heavy ML frameworks unless you have a specific reason.


def generate_signals(data) -> pd.Series:
    """Default strategy: low-volatility momentum.

    Combines recent momentum (20d return) with low volatility preference.
    Top 30 stocks by composite score, equal weight.

    Replace this logic with your own ideas. Available features include:
      ret_1d, ret_5d, ret_10d, ret_20d, ret_60d, vol_20d, vol_60d,
      ma_5, ma_10, ma_20, ma_60, ma_5_dev, ma_10_dev, ma_20_dev, ma_60_dev,
      ma_5_20_cross, ma_10_60_cross,
      macd_dif, macd_dea, macd_hist, macd_signal, macd_divergence,
      rsi_14, boll_pct_b, boll_width,
      atr_14, atr_pct, k, d, j,
      obv, obv_ma, obv_signal,
      volume_ratio, amount_ratio, turnover_rate, turnover_diff, turnover_ma5,
      vp_corr_10, high_low_spread, gap, intraday_mom,
      consec_up, consec_down, relative_strength, rs_5d, rs_20d,
      mcap_proxy, mcap_rank, illiq, illiq_20d,
      pe, pb, market_cap, name
    """
    today = data.today()
    if today.empty:
        return pd.Series(dtype=float)

    codes = data.codes_with_data(min_history=60)
    today = today[today.index.isin(codes)]
    if today.empty:
        return pd.Series(dtype=float)

    # --- Composite score ---
    score = pd.Series(0.0, index=today.index)

    # Momentum factor: prefer stocks with strong 20d return
    if "ret_20d" in today.columns:
        mom = today["ret_20d"].rank(pct=True)
        score += mom * 0.5

    # Low volatility: penalize high volatility
    if "vol_20d" in today.columns:
        vol_rank = (1 - today["vol_20d"].rank(pct=True))  # lower vol = higher score
        score += vol_rank * 0.3

    # Avoid extreme RSI (overbought)
    if "rsi_14" in today.columns:
        rsi_penalty = 1 - abs(today["rsi_14"] - 50) / 50
        score += rsi_penalty.fillna(0).rank(pct=True) * 0.2

    # --- Filter and normalize ---
    score = score.dropna()
    if score.empty:
        return pd.Series(dtype=float)

    # Keep top 50 candidates
    score = score.sort_values(ascending=False).head(50)

    # Normalize to weights
    weights = score / score.sum()
    return weights


# ─── Alternative strategies (for reference) ───────────────────────────────────

def momentum_pure(data) -> pd.Series:
    """Pure price momentum: buy recent winners."""
    today = data.today()
    codes = data.codes_with_data(60)
    today = today[today.index.isin(codes)]

    if "ret_20d" not in today.columns:
        return pd.Series(dtype=float)

    score = today["ret_20d"].rank(pct=True)
    score = score[score > 0.7]  # top 30%
    if score.empty:
        return pd.Series(dtype=float)
    return score / score.sum()


def mean_reversion(data) -> pd.Series:
    """Mean reversion: buy recent losers (A-share classic)."""
    today = data.today()
    codes = data.codes_with_data(60)
    today = today[today.index.isin(codes)]

    if "ret_5d" not in today.columns:
        return pd.Series(dtype=float)

    # Short-term losers, but filter out falling knives with RSI
    score = (1 - today["ret_5d"].rank(pct=True))  # worst 5d = highest score
    if "rsi_14" in today.columns:
        oversold_filter = (today["rsi_14"] < 40).astype(float)
        score *= oversold_filter
    if "vol_20d" in today.columns:
        # prefer lower volatility among the oversold
        vol_score = (1 - today["vol_20d"].rank(pct=True))
        score *= vol_score

    score = score.dropna()
    score = score[score > score.quantile(0.7)]
    if score.empty:
        return pd.Series(dtype=float)
    return score / score.sum()


def value_quality(data) -> pd.Series:
    """Value + quality: low PE/PB, stable momentum, good liquidity."""
    today = data.today()
    codes = data.codes_with_data(60)
    today = today[today.index.isin(codes)]

    score = pd.Series(0.0, index=today.index)

    # Low PE
    if "pe" in today.columns:
        pe = today["pe"].replace([np.inf, -np.inf], np.nan)
        score += pe.dropna().rank(pct=True, ascending=False) * 0.3  # lower PE = better

    # Low PB
    if "pb" in today.columns:
        pb = today["pb"].replace([np.inf, -np.inf], np.nan)
        score += pb.dropna().rank(pct=True, ascending=False) * 0.2

    # Moderate positive momentum
    if "ret_20d" in today.columns:
        mom = today["ret_20d"]
        # prefer positive but not extreme returns
        ideal = 1 - abs(mom.rank(pct=True) - 0.7)
        score += ideal * 0.3

    # Liquidity (avoid illiquid stocks)
    if "illiq_20d" in today.columns:
        liq = (1 - today["illiq_20d"].rank(pct=True))  # lower illiq = higher liquidity
        score += liq * 0.2

    score = score.dropna()
    score = score.sort_values(ascending=False).head(40)
    if score.empty:
        return pd.Series(dtype=float)
    return score / score.sum()


def breakout(data) -> pd.Series:
    """Breakout: volume surge + price breaking MA + bullish MACD."""
    today = data.today()
    codes = data.codes_with_data(60)
    today = today[today.index.isin(codes)]

    required = ["volume_ratio", "ma_20_dev", "macd_signal"]
    if not all(c in today.columns for c in required):
        return pd.Series(dtype=float)

    conditions = (
        (today["volume_ratio"] > 1.5) &           # volume 1.5x average
        (today["ma_20_dev"] > 0.02) &             # price > 2% above MA20
        (today["macd_signal"] == 1) &             # MACD bullish
        (today["ret_20d"].rank(pct=True) > 0.3)   # not in free-fall
    )
    candidates = today[conditions]
    if candidates.empty:
        return pd.Series(dtype=float)

    # Among breakouts, prefer those with lower volatility
    if "vol_20d" in candidates.columns:
        score = (1 - candidates["vol_20d"].rank(pct=True))
    else:
        score = pd.Series(1.0, index=candidates.index)

    score = score.head(20)
    return score / score.sum()
