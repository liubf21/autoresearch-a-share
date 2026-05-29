"""
backtest.py — A-share backtesting engine with realistic market constraints.

Fixed file. The agent runs this to evaluate strategy performance.
Outputs metrics to results/latest.json and compares against results/best.json.

Usage:
    python backtest.py                    # run with current strategy.py
    python backtest.py --start 2020-01-01 # custom start date
    python backtest.py --capital 1000000  # initial capital
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from importlib import reload as _reload
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FEATURES_PATH = DATA_DIR / "features.parquet"
META_PATH = DATA_DIR / "metadata.json"

warnings.filterwarnings("ignore", category=FutureWarning)


# ─── train / val / test splits ────────────────────────────────────────────────
#
# Methodology: single holdout split, no peeking.
#
#   warmup  2014-01 → 2016-12  (features only, no trading; long-window
#                               indicators get 3y of lookback)
#   train   2017-01 → 2022-12  (6y; agent iterates here, sees these metrics,
#                               best_train.json tracks improvements)
#   val     2023-01 → 2024-06  (1.5y; guardrail — agent runs this manually
#                               to check for overfitting. If train improves
#                               for N iterations without val improving,
#                               STOP.)
#   test    2024-07 → 2026-05  (~2y; SACRED. Run once per research phase
#                               via `--split test`, then freeze and move on.
#                               Do NOT iterate strategy.py based on test
#                               metrics — that defeats the entire point.)
#
# Why one holdout and not walk-forward: the autoresearch loop's signal IS
# train-metric. Adding walk-forward just gives the agent another knob to
# overfit on ("at which fold does my strategy work best?"). Start simple,
# stay honest. Upgrade later if and only if we have a real signal to
# preserve.

SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2017-01-01", "2022-12-31"),
    "val":   ("2023-01-01", "2024-06-30"),
    "test":  ("2024-07-01", "2026-12-31"),  # capped by data availability
}


def _split_paths(split: str) -> tuple[Path, Path]:
    """Return (latest_path, best_path) for a given split name."""
    return (
        RESULTS_DIR / f"latest_{split}.json",
        RESULTS_DIR / f"best_{split}.json",
    )


# ─── market rules ─────────────────────────────────────────────────────────────

def _price_limit(code: str) -> float:
    """Return price limit ratio for a stock code.
    10% for main board (60xxxx, 00xxxx), 20% for ChiNext (30xxxx) and STAR (688xxx).
    BJ (8xxxxx, 4xxxxx) uses 30%.
    """
    if code.startswith(("30", "688")):
        return 0.20
    if code.startswith(("8", "4")):
        return 0.30
    return 0.10


def _is_st(code: str) -> bool:
    """Check if code corresponds to an ST stock. ST codes are flagged in name field."""
    return False  # handled via name field in data, not code prefix


def _is_valid_trade(side: str, code: str, next_day: pd.Series) -> bool:
    """Check if a trade can be executed given price limits and suspension.

    side: 'buy' or 'sell'
    next_day: row from features DataFrame for (date, code)
    """
    if next_day.empty or pd.isna(next_day.get("close", np.nan)):
        return False
    # Reject any row with non-positive prices — qfq artifact on high-dividend
    # stocks. These dates are not tradable.
    for field in ("open", "close"):
        v = next_day.get(field, np.nan)
        if pd.isna(v) or float(v) <= 0:
            return False

    vol = next_day.get("volume", 0)
    if vol is None or vol == 0:
        return False  # suspended

    pct = next_day.get("pct_change", 0)
    if pct is None:
        return True  # data missing, allow trade optimistically

    limit = _price_limit(code)
    if side == "buy" and pct >= limit * 100 - 0.1:
        return False  # limit up, can't buy
    if side == "sell" and pct <= -limit * 100 + 0.1:
        return False  # limit down, can't sell
    return True


# ─── cost model ───────────────────────────────────────────────────────────────

STAMP_TAX = 0.0005       # 0.05% sell only (since 2024-08)
COMMISSION = 0.00025     # 0.025% both sides
MIN_COMMISSION = 5.0     # minimum 5 CNY per trade
SLIPPAGE = 0.0001        # 0.01% both sides


def buy_cost(amount: float) -> float:
    c = max(amount * COMMISSION, MIN_COMMISSION)
    return c + amount * SLIPPAGE


def sell_cost(amount: float) -> float:
    c = max(amount * COMMISSION, MIN_COMMISSION)
    return c + amount * (STAMP_TAX + SLIPPAGE)


# ─── backtest engine ──────────────────────────────────────────────────────────

def run_backtest(
    features: pd.DataFrame,
    generate_signals,
    start_date: str = "2020-01-01",
    end_date: str | None = None,
    initial_capital: float = 1_000_000.0,
    max_positions: int = 30,
    rebalance_freq: int = 1,   # rebalance every N trading days
    allow_short: bool = False,
    verbose: bool = True,
) -> dict:
    """Run a daily-frequency backtest with A-share rules.

    Args:
        features: MultiIndex (date, code) DataFrame with all features
        generate_signals: strategy function (DailyData) -> pd.Series of weights
        start_date: backtest start (YYYY-MM-DD)
        end_date: backtest end, defaults to last available date
        initial_capital: starting cash in CNY
        max_positions: cap on number of simultaneous holdings
        rebalance_freq: trade every N trading days (1 = daily)
        allow_short: enable short selling (requires position_short col)
        verbose: print progress

    Returns:
        dict with metrics, daily returns, and trade logs
    """
    from prepare import DailyData

    all_dates = sorted(features.index.get_level_values("date").unique())
    date_index = pd.Index(all_dates)
    start_dt = pd.Timestamp(start_date)
    if end_date:
        end_dt = pd.Timestamp(end_date)
    else:
        end_dt = all_dates[-1]

    trade_dates = [d for d in all_dates if start_dt <= d <= end_dt]
    if len(trade_dates) < 20:
        raise ValueError(f"Backtest period too short: {len(trade_dates)} trading days")

    if verbose:
        print(f"Backtest: {trade_dates[0].date()} → {trade_dates[-1].date()}")
        print(f"  {len(trade_dates)} trading days, capital={initial_capital:,.0f}")

    # state
    cash = initial_capital
    holdings = {}        # code -> shares
    portfolio_values = []
    daily_returns = []
    trades_log = []
    turnover_daily = []

    for i, date in enumerate(trade_dates):
        # locate next trading day for T+1 execution
        try:
            date_idx = date_index.get_loc(date)
            next_date = all_dates[date_idx + 1] if date_idx + 1 < len(all_dates) else date
        except (KeyError, IndexError):
            next_date = date

        # --- 1. generate signals ---
        dd = DailyData(features, current_date=date)
        codes_with_data = dd.codes_with_data(min_history=60)

        try:
            raw_weights = generate_signals(dd)
        except Exception as e:
            if verbose:
                print(f"  [{date.date()}] signal error: {e}, skipping")
            # hold current positions
            raw_weights = pd.Series(dtype=float)

        if raw_weights is None or raw_weights.empty:
            raw_weights = pd.Series(dtype=float)

        # --- 2. filter and normalize weights ---
        weights = _filter_weights(raw_weights, codes_with_data, allow_short, max_positions)

        # --- 3. execute trades at T+1 open prices ---
        # get next day's data for execution
        try:
            next_features = features.xs(next_date, level="date")
        except KeyError:
            next_features = pd.DataFrame()

        total_value_before = cash + _holdings_value(holdings, next_features)
        trade_count = 0
        trade_volume = 0.0

        # Rebalance only on schedule
        if i % rebalance_freq == 0 and not weights.empty:
            # Compute target portfolio value (deduct costs reserve)
            target_gross = total_value_before
            target_allocations = {}

            # Sell first (positions not in new weights, or reduced)
            sells = []
            for code, shares in list(holdings.items()):
                if code not in weights.index or weights.get(code, 0) <= 0:
                    sells.append(code)
                    continue
                # weight kept but possibly reduced — only checkable if we have a price
                if code not in next_features.index:
                    continue  # suspended / no data tomorrow, hold
                price = float(next_features.loc[code, "open"])
                target_shares = int(weights[code] * target_gross / max(price, 0.01))
                if target_shares < shares:
                    sells.append(code)

            for code in sells:
                if code not in holdings or code not in next_features.index:
                    continue  # suspended / no data → hold the position
                row = next_features.loc[code]
                if not isinstance(row, pd.Series):
                    continue
                if not _is_valid_trade("sell", code, row):
                    continue  # CRITICAL: limit-down / suspended → must keep position,
                              # do NOT del holdings[code] (was a vaporization bug)
                price = float(row["open"])
                shares_to_sell = holdings[code]
                amount = price * shares_to_sell
                cost = sell_cost(amount)
                cash += amount - cost
                trade_volume += amount
                trade_count += 1
                trades_log.append({
                    "date": next_date, "code": code, "side": "sell",
                    "price": price, "shares": shares_to_sell, "cost": cost,
                })
                del holdings[code]

            # Buy (new or increased positions)
            # Recalculate target weights after sells
            total_after_sells = cash + _holdings_value(holdings, next_features)
            for code in weights.index:
                if code not in next_features.index:
                    continue
                row = next_features.loc[code]
                if not isinstance(row, pd.Series):
                    continue
                tgt_value = float(weights[code]) * total_after_sells
                current_value = holdings.get(code, 0) * float(row["open"])
                diff = tgt_value - current_value
                if diff > 100:  # minimum meaningful trade
                    if _is_valid_trade("buy", code, row):
                        price = float(row["open"])
                        shares_to_buy = int(diff / price)
                        if shares_to_buy == 0:
                            continue
                        # round to 100-share lots (A-share convention)
                        shares_to_buy = (shares_to_buy // 100) * 100
                        if shares_to_buy == 0:
                            continue
                        amount = price * shares_to_buy
                        cost = buy_cost(amount)
                        if amount + cost <= cash:
                            cash -= amount + cost
                            holdings[code] = holdings.get(code, 0) + shares_to_buy
                            trade_volume += amount
                            trade_count += 1
                            trades_log.append({
                                "date": next_date, "code": code, "side": "buy",
                                "price": price, "shares": shares_to_buy, "cost": cost,
                            })

        # --- 4. mark-to-market at close ---
        portfolio_value = cash + _holdings_value(holdings, next_features)
        portfolio_values.append({
            "date": next_date,
            "value": portfolio_value,
            "cash": cash,
            "holdings_value": portfolio_value - cash,
            "n_holdings": len(holdings),
            "trades": trade_count,
        })

        if i > 0 and portfolio_values[-2]["value"] > 0:
            ret = portfolio_value / portfolio_values[-2]["value"] - 1
            daily_returns.append({"date": next_date, "return": ret})

        if trade_volume > 0 and total_value_before > 0:
            turnover_daily.append(trade_volume / total_value_before)

    # --- compute metrics ---
    metrics = _compute_metrics(
        portfolio_values, daily_returns, turnover_daily,
        initial_capital, trade_dates,
    )
    metrics["start_date"] = str(start_dt.date())
    metrics["end_date"] = str(end_dt.date())
    metrics["timestamp"] = datetime.now().isoformat()

    return {
        "metrics": metrics,
        "portfolio_values": portfolio_values,
        "daily_returns": daily_returns,
        "trades": trades_log,
    }


def _filter_weights(
    raw: pd.Series,
    valid_codes: list[str],
    allow_short: bool,
    max_positions: int,
) -> pd.Series:
    """Clean and normalize weights."""
    w = raw.dropna()
    # keep only codes with data
    w = w[w.index.isin(valid_codes)]
    if w.empty:
        return w

    # remove extreme outliers
    q99 = w.abs().quantile(0.99)
    if q99 > 0:
        w = w.clip(lower=-q99 * 2, upper=q99 * 2)

    # long-only: drop negative weights
    if not allow_short:
        w = w[w > 0]

    if w.empty:
        return w

    # keep top N by absolute weight
    w = w.abs().sort_values(ascending=False).head(max_positions)

    # normalize to sum to 1
    total = w.sum()
    if total > 0:
        w = w / total
    return w


def _holdings_value(holdings: dict, prices: pd.DataFrame) -> float:
    """Mark holdings to market using today's close.

    Safety: refuses to use close ≤ 0 (qfq artifacts on high-dividend stocks
    can yield negative adjusted prices). Such positions are skipped — i.e.,
    valued at 0 for that day. The caller should ideally carry-forward the
    last good close, but skipping is preferable to negative portfolio value.
    """
    if not holdings or prices.empty:
        return 0.0
    val = 0.0
    for code, shares in holdings.items():
        if code not in prices.index:
            continue
        px = prices.loc[code]
        if isinstance(px, pd.DataFrame):
            px = px.iloc[0]
        if not isinstance(px, pd.Series):
            continue
        close = px.get("close", np.nan)
        if pd.isna(close) or close <= 0:
            continue
        val += shares * float(close)
    return val


# ─── metrics ──────────────────────────────────────────────────────────────────

def _compute_metrics(
    portfolio_values: list[dict],
    daily_returns: list[dict],
    turnover_daily: list[float],
    initial_capital: float,
    trade_dates: list,
) -> dict:
    if not daily_returns:
        return {"error": "no daily returns computed"}

    returns = pd.Series([r["return"] for r in daily_returns])
    values = pd.Series([p["value"] for p in portfolio_values])

    n_days = len(returns)
    n_years = n_days / 252

    total_return = values.iloc[-1] / initial_capital - 1
    ann_return = (1 + total_return) ** (1 / max(n_years, 0.01)) - 1
    ann_vol = returns.std() * np.sqrt(252)
    rf = 0.025  # risk-free rate (China 10Y bond ~2.5%)
    sharpe = (ann_return - rf) / (ann_vol + 1e-12)

    # max drawdown
    cummax = values.cummax()
    drawdowns = (values - cummax) / cummax
    max_dd = drawdowns.min()
    calmar = ann_return / (abs(max_dd) + 1e-12)

    # win rate
    win_rate = (returns > 0).mean()

    # profit/loss ratio
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
    profit_loss_ratio = avg_win / (avg_loss + 1e-12)

    # turnover
    avg_turnover = np.mean(turnover_daily) if turnover_daily else 0
    ann_turnover = avg_turnover * 252

    # IC (rank correlation of signal weight with next-day return)
    # simplified: not a true IC without forward returns, computed from P&L
    # For a proper IC, use _compute_ic() separately

    # tail risk: 95% VaR, 99% VaR, max single-day loss
    var_95 = returns.quantile(0.05)
    var_99 = returns.quantile(0.01)
    max_daily_loss = returns.min()

    metrics = {
        "total_return": round(total_return, 6),
        "ann_return": round(ann_return, 6),
        "ann_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar_ratio": round(calmar, 4),
        "win_rate": round(win_rate, 4),
        "profit_loss_ratio": round(profit_loss_ratio, 4),
        "avg_daily_turnover": round(avg_turnover, 6),
        "ann_turnover": round(ann_turnover, 4),
        "var_95": round(var_95, 6),
        "var_99": round(var_99, 6),
        "max_daily_loss": round(max_daily_loss, 6),
        "n_trading_days": n_days,
        "n_years": round(n_years, 2),
        "final_value": round(values.iloc[-1], 2),
        "initial_capital": initial_capital,
    }

    return metrics


# ─── result persistence and comparison ────────────────────────────────────────

def save_result(result: dict, path: Path, split: str | None = None):
    """Save backtest result to a JSON file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "split": split,
        "metrics": result["metrics"],
        # don't save full daily series to keep JSON small
        "portfolio_summary": {
            "start_value": result["portfolio_values"][0]["value"] if result["portfolio_values"] else 0,
            "end_value": result["portfolio_values"][-1]["value"] if result["portfolio_values"] else 0,
        },
        "n_trades": len(result["trades"]),
    }
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=str)


def compare_and_promote(
    result: dict,
    split: str,
    objective: str = "calmar_ratio",
) -> dict:
    """Compare latest result with the best for this split. Promote on improvement.

    Each split has its own best_<split>.json — train results never leak into
    val tracking and vice versa.

    Args:
        result: the backtest result dict
        split: split name ('train', 'val', or 'test'); also picks the file paths
        objective: metric to optimize (higher-is-better)

    Returns:
        dict with comparison info
    """
    latest_path, best_path = _split_paths(split)
    save_result(result, latest_path, split=split)
    current = result["metrics"]
    improved = False

    if not best_path.exists():
        save_result(result, best_path, split=split)
        improved = True
        best = current
    else:
        with open(best_path) as f:
            best_data = json.load(f)
        best = best_data.get("metrics", best_data)

        current_val = current.get(objective, float("-inf"))
        best_val = best.get(objective, float("-inf"))
        if current_val > best_val:
            save_result(result, best_path, split=split)
            improved = True

    comparison = {
        "split": split,
        "improved": improved,
        "objective": objective,
        "current_value": current.get(objective),
        "best_value": best.get(objective) if not improved else current.get(objective),
        "metrics_current": current,
        "metrics_best": best if not improved else current,
    }
    comparison_path = RESULTS_DIR / f"comparison_{split}.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    return comparison


# ─── report ───────────────────────────────────────────────────────────────────

def print_report(metrics: dict):
    """Pretty-print backtest metrics."""
    print("\n" + "=" * 50)
    print("  BACKTEST RESULTS")
    print("=" * 50)
    print(f"  Period:        {metrics.get('start_date', '?')} → {metrics.get('end_date', '?')}")
    print(f"  Trading days:  {metrics.get('n_trading_days', '?')}")
    print(f"  Years:         {metrics.get('n_years', '?'):.2f}")
    print(f"  ---")
    print(f"  Total Return:  {metrics.get('total_return', 0):.2%}")
    print(f"  Ann Return:    {metrics.get('ann_return', 0):.2%}")
    print(f"  Ann Vol:       {metrics.get('ann_volatility', 0):.2%}")
    print(f"  Sharpe:        {metrics.get('sharpe_ratio', 0):.2f}")
    print(f"  Max DD:        {metrics.get('max_drawdown', 0):.2%}")
    print(f"  Calmar:        {metrics.get('calmar_ratio', 0):.2f}")
    print(f"  Win Rate:      {metrics.get('win_rate', 0):.2%}")
    print(f"  P/L Ratio:     {metrics.get('profit_loss_ratio', 0):.2f}")
    print(f"  Daily Turn:    {metrics.get('avg_daily_turnover', 0):.4%}")
    print(f"  VaR 95%:       {metrics.get('var_95', 0):.4%}")
    print(f"  Final Value:   ¥{metrics.get('final_value', 0):,.0f}")
    print("=" * 50)


def plot_curve(result: dict, save_path: str | None = None):
    """Plot cumulative return and drawdown curves."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot.")
        return

    pv = pd.DataFrame(result["portfolio_values"])
    if pv.empty:
        return
    pv["date"] = pd.to_datetime(pv["date"])
    pv = pv.set_index("date")
    pv["cum_return"] = pv["value"] / pv["value"].iloc[0] - 1
    pv["drawdown"] = pv["value"] / pv["value"].cummax() - 1

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax1.plot(pv.index, pv["cum_return"] * 100, color="#1f77b4", linewidth=0.8)
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.set_title("A-Share AutoResearch — Backtest Result")
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    ax2.fill_between(pv.index, 0, pv["drawdown"] * 100, color="#d62728", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Chart saved to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def _load_strategy():
    """Dynamically load strategy module."""
    sys.path.insert(0, str(ROOT))
    import strategy
    _reload(strategy)
    return strategy.generate_signals


def _run_one_split(
    features,
    generate_signals,
    split: str,
    capital: float,
    positions: int,
    rebalance: int,
    objective: str,
    compare: bool,
    verbose: bool = True,
) -> dict:
    """Run backtest on one named split. Returns the result dict.

    - train, val: auto-promote on improvement via best_<split>.json.
    - test: never auto-promotes. Writes a timestamped snapshot to
      results/test_final_<YYYYMMDD_HHMMSS>.json so each test run is preserved
      and a human (not the agent loop) decides what to do with it.
    """
    start, end = SPLITS[split]
    t0 = time.time()
    result = run_backtest(
        features=features,
        generate_signals=generate_signals,
        start_date=start,
        end_date=end,
        initial_capital=capital,
        max_positions=positions,
        rebalance_freq=rebalance,
        verbose=verbose,
    )
    elapsed = time.time() - t0

    if verbose:
        print_report(result["metrics"])
        print(f"\n  [{split}] backtest completed in {elapsed:.1f}s")

    if compare:
        if split == "test":
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap = RESULTS_DIR / f"test_final_{ts}.json"
            save_result(result, snap, split="test")
            if verbose:
                print(f"  [test] snapshot written to {snap.name}")
                print(f"  [test] held-out result — do NOT iterate strategy.py "
                      f"based on this number.")
        else:
            comp = compare_and_promote(result, split=split, objective=objective)
            status = "IMPROVED ✓" if comp["improved"] else "no improvement"
            if verbose:
                print(f"  [{split}] vs best [{objective}]: {status}")
                print(f"    current: {comp['current_value']:.4f}")
                print(f"    best:    {comp['best_value']:.4f}")
            result["comparison"] = comp

    return result


def _print_split_table(results: dict[str, dict]):
    """Print a side-by-side metrics table across splits."""
    metric_rows = [
        ("Period",      lambda m: f"{m.get('start_date', '?')} → {m.get('end_date', '?')}"),
        ("Years",       lambda m: f"{m.get('n_years', 0):.2f}"),
        ("Ann Return",  lambda m: f"{m.get('ann_return', 0):>7.2%}"),
        ("Ann Vol",     lambda m: f"{m.get('ann_volatility', 0):>7.2%}"),
        ("Sharpe",      lambda m: f"{m.get('sharpe_ratio', 0):>7.2f}"),
        ("Max DD",      lambda m: f"{m.get('max_drawdown', 0):>7.2%}"),
        ("Calmar",      lambda m: f"{m.get('calmar_ratio', 0):>7.2f}"),
        ("Win Rate",    lambda m: f"{m.get('win_rate', 0):>7.2%}"),
        ("Daily Turn",  lambda m: f"{m.get('avg_daily_turnover', 0):>7.2%}"),
    ]
    splits_order = [s for s in ("train", "val", "test") if s in results]
    col_w = 28
    header = "  " + "Metric".ljust(14) + "".join(s.upper().center(col_w) for s in splits_order)
    print("\n" + "=" * len(header))
    print("  SPLIT COMPARISON")
    print("=" * len(header))
    print(header)
    print("  " + "-" * (14 + col_w * len(splits_order)))
    for label, fmt in metric_rows:
        row = "  " + label.ljust(14)
        for s in splits_order:
            row += fmt(results[s]["metrics"]).center(col_w)
        print(row)
    print("=" * len(header))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A-share strategy backtesting")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test", "all"],
                        help="Which holdout to run. 'all' runs train+val+test "
                             "side-by-side and does NOT touch best_*.json.")
    parser.add_argument("--start", type=str, default=None,
                        help="Custom start date (overrides --split window)")
    parser.add_argument("--end", type=str, default=None,
                        help="Custom end date (overrides --split window)")
    parser.add_argument("--capital", type=float, default=1_000_000,
                        help="Initial capital in CNY")
    parser.add_argument("--positions", type=int, default=30,
                        help="Max number of positions")
    parser.add_argument("--rebalance", type=int, default=1,
                        help="Rebalance frequency in trading days")
    parser.add_argument("--objective", type=str, default="calmar_ratio",
                        help="Optimization objective metric")
    parser.add_argument("--plot", action="store_true",
                        help="Generate and save chart")
    parser.add_argument("--no-compare", action="store_true",
                        help="Skip comparison with previous best")
    args = parser.parse_args()

    print("Loading features...")
    from prepare import load_features
    features = load_features()

    print("Loading strategy...")
    generate_signals = _load_strategy()

    # custom window: bypass split machinery entirely
    if args.start is not None or args.end is not None:
        if args.split != "train":
            print(f"  [warn] --start/--end given; ignoring --split {args.split}")
        t0 = time.time()
        result = run_backtest(
            features=features,
            generate_signals=generate_signals,
            start_date=args.start or "2020-01-01",
            end_date=args.end,
            initial_capital=args.capital,
            max_positions=args.positions,
            rebalance_freq=args.rebalance,
            verbose=True,
        )
        print_report(result["metrics"])
        print(f"\n  Backtest completed in {time.time() - t0:.1f}s "
              f"(custom window — best.json untouched)")

    elif args.split == "all":
        # diagnostic mode: run every split, print comparison, never touch best
        results: dict[str, dict] = {}
        for s in ("train", "val", "test"):
            print(f"\n=== Running split: {s} ({SPLITS[s][0]} → {SPLITS[s][1]}) ===")
            results[s] = _run_one_split(
                features, generate_signals, s,
                capital=args.capital, positions=args.positions,
                rebalance=args.rebalance, objective=args.objective,
                compare=False, verbose=True,
            )
        _print_split_table(results)
        print("\n  (--split all is diagnostic; best_*.json files untouched)")

    else:
        result = _run_one_split(
            features, generate_signals, args.split,
            capital=args.capital, positions=args.positions,
            rebalance=args.rebalance, objective=args.objective,
            compare=not args.no_compare, verbose=True,
        )
        if args.plot:
            chart_path = RESULTS_DIR / f"equity_curve_{args.split}.png"
            plot_curve(result, save_path=str(chart_path))
