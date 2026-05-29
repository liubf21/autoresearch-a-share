"""Replay the backtest around Feb 3 2020 with per-step tracing."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from prepare import load_features, DailyData
import strategy
from backtest import _filter_weights, _holdings_value, _is_valid_trade, buy_cost, sell_cost

features = load_features()
all_dates = features.index.levels[0]

# walk from 2020-01-21 → 2020-02-04 manually
window = [d for d in all_dates if pd.Timestamp("2020-01-20") <= d <= pd.Timestamp("2020-02-05")]
print("Dates:", [d.date() for d in window])

cash = 1_000_000.0
holdings = {}

for i, date in enumerate(window[:-1]):
    next_date = window[i + 1]
    dd = DailyData(features, current_date=date)
    codes_with_data = dd.codes_with_data(min_history=60)
    raw = strategy.generate_signals(dd)
    weights = _filter_weights(raw, codes_with_data, allow_short=False, max_positions=30)
    next_features = features.xs(next_date, level="date")

    before = cash + _holdings_value(holdings, next_features)
    n_holds_before = len(holdings)

    # diagnostic: how many holdings are in next_features?
    in_feed = sum(1 for c in holdings if c in next_features.index)

    trades = 0
    sells = []
    for code, shares in list(holdings.items()):
        if code not in weights.index or weights.get(code, 0) <= 0:
            sells.append(code)
            continue
        if code not in next_features.index:
            continue
        price = float(next_features.loc[code, "open"])
        target_shares = int(weights[code] * before / max(price, 0.01))
        if target_shares < shares:
            sells.append(code)

    sell_failed = 0
    for code in sells:
        if code in holdings and code in next_features.index:
            row = next_features.loc[code]
            if not isinstance(row, pd.Series):
                continue
            if _is_valid_trade("sell", code, row):
                price = float(row["open"])
                amount = price * holdings[code]
                c = sell_cost(amount)
                cash += amount - c
                trades += 1
                del holdings[code]
            else:
                sell_failed += 1

    after_sells = cash + _holdings_value(holdings, next_features)
    buy_failed = 0
    n_buys = 0
    for code in weights.index:
        if code not in next_features.index:
            continue
        row = next_features.loc[code]
        if not isinstance(row, pd.Series):
            continue
        tgt_value = float(weights[code]) * after_sells
        current_value = holdings.get(code, 0) * float(row["open"])
        diff = tgt_value - current_value
        if diff > 100:
            if _is_valid_trade("buy", code, row):
                price = float(row["open"])
                shares_to_buy = (int(diff / price) // 100) * 100
                if shares_to_buy == 0:
                    continue
                amount = price * shares_to_buy
                c = buy_cost(amount)
                if amount + c <= cash:
                    cash -= amount + c
                    holdings[code] = holdings.get(code, 0) + shares_to_buy
                    trades += 1
                    n_buys += 1
                else:
                    buy_failed += 1
            else:
                buy_failed += 1

    portfolio = cash + _holdings_value(holdings, next_features)

    # also compute mark using OPEN instead of close
    open_mark = cash + sum(
        h * float(next_features.loc[c, "open"]) if c in next_features.index else 0
        for c, h in holdings.items()
    )

    print(f"\n[{date.date()} → {next_date.date()}]")
    print(f"  weights: {len(weights)} stocks, codes_with_data: {len(codes_with_data)}")
    print(f"  holdings_before: {n_holds_before}, in_next_feed: {in_feed}")
    print(f"  sells_planned: {len(sells)}, sell_failed: {sell_failed}")
    print(f"  buys_done: {n_buys}, buy_failed: {buy_failed}, total_trades: {trades}")
    print(f"  cash: {cash:,.0f}, holdings: {len(holdings)}")
    print(f"  portfolio (close-mark): {portfolio:,.0f} (open-mark: {open_mark:,.0f})")
