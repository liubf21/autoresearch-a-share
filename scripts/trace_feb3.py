"""Replay the exact backtest from 2020-01-01 with per-day holdings state dump."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from prepare import load_features, DailyData
import strategy
from backtest import (
    _filter_weights, _holdings_value, _is_valid_trade,
    buy_cost, sell_cost,
)

features = load_features()
all_dates = list(features.index.levels[0])
start = pd.Timestamp("2020-01-01")
end = pd.Timestamp("2020-02-10")
trade_dates = [d for d in all_dates if start <= d <= end]

cash = 1_000_000.0
holdings: dict[str, int] = {}
prev_value = 1_000_000.0

print(f"Replaying {len(trade_dates)} days...")
for i, date in enumerate(trade_dates):
    next_idx = all_dates.index(date) + 1
    next_date = all_dates[next_idx] if next_idx < len(all_dates) else date

    dd = DailyData(features, current_date=date)
    codes_with_data = dd.codes_with_data(min_history=60)
    raw = strategy.generate_signals(dd)
    weights = _filter_weights(raw, codes_with_data, allow_short=False, max_positions=30)

    try:
        next_features = features.xs(next_date, level="date")
    except KeyError:
        next_features = pd.DataFrame()

    total_value_before = cash + _holdings_value(holdings, next_features)
    target_gross = total_value_before

    sells_planned = []
    for code, shares in list(holdings.items()):
        if code not in weights.index or weights.get(code, 0) <= 0:
            sells_planned.append(code)
            continue
        if code not in next_features.index:
            continue
        price = float(next_features.loc[code, "open"])
        target_shares = int(weights[code] * target_gross / max(price, 0.01))
        if target_shares < shares:
            sells_planned.append(code)

    sells_done = 0
    for code in sells_planned:
        if code in holdings and code in next_features.index:
            row = next_features.loc[code]
            if not isinstance(row, pd.Series):
                continue
            if _is_valid_trade("sell", code, row):
                price = float(row["open"])
                amount = price * holdings[code]
                c = sell_cost(amount)
                cash += amount - c
                sells_done += 1
                del holdings[code]

    after_sells_value = cash + _holdings_value(holdings, next_features)
    buys_done = 0
    for code in weights.index:
        if code not in next_features.index:
            continue
        row = next_features.loc[code]
        if not isinstance(row, pd.Series):
            continue
        tgt_value = float(weights[code]) * after_sells_value
        current_value = holdings.get(code, 0) * float(row["open"])
        diff = tgt_value - current_value
        if diff > 100:
            if _is_valid_trade("buy", code, row):
                price = float(row["open"])
                shares_to_buy = int(diff / price)
                if shares_to_buy == 0:
                    continue
                shares_to_buy = (shares_to_buy // 100) * 100
                if shares_to_buy == 0:
                    continue
                amount = price * shares_to_buy
                c = buy_cost(amount)
                if amount + c <= cash:
                    cash -= amount + c
                    holdings[code] = holdings.get(code, 0) + shares_to_buy
                    buys_done += 1

    final_value = cash + _holdings_value(holdings, next_features)
    ret = final_value / prev_value - 1 if prev_value > 0 else 0
    prev_value = final_value

    is_critical = (next_date >= pd.Timestamp("2020-01-22") and
                   next_date <= pd.Timestamp("2020-02-05"))
    if i < 3 or is_critical or i % 5 == 0:
        print(f"  [{date.date()} → {next_date.date()}] "
              f"sells={sells_done}/{len(sells_planned)} buys={buys_done} "
              f"n_holdings={len(holdings)} "
              f"cash={cash:,.0f} value={final_value:,.0f} ret={ret:+.4%}")
