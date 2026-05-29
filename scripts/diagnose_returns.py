"""Diagnose the source of catastrophic daily drops in the backtest."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from prepare import load_features, DailyData
from backtest import run_backtest
import strategy

features = load_features()
result = run_backtest(
    features=features,
    generate_signals=strategy.generate_signals,
    start_date="2020-01-01",
    end_date="2026-05-28",
    verbose=False,
)

pv = pd.DataFrame(result["portfolio_values"])
pv["date"] = pd.to_datetime(pv["date"])
pv = pv.sort_values("date").reset_index(drop=True)
pv["ret"] = pv["value"].pct_change()
pv["holdings_value"] = pv["holdings_value"].astype(float)
pv["cash"] = pv["cash"].astype(float)
pv["n_holdings"] = pv["n_holdings"].astype(int)
pv["pct_in_market"] = pv["holdings_value"] / pv["value"].clip(lower=1)

# show top 15 worst days
print("\n=== Worst 15 daily returns ===")
worst = pv.nsmallest(15, "ret")[["date", "value", "cash", "holdings_value",
                                  "n_holdings", "trades", "ret", "pct_in_market"]]
print(worst.to_string(index=False))

# show top 15 best days (recoveries?)
print("\n=== Best 15 daily returns ===")
best = pv.nlargest(15, "ret")[["date", "value", "cash", "holdings_value",
                                "n_holdings", "trades", "ret", "pct_in_market"]]
print(best.to_string(index=False))

# look for crashes followed by recoveries (suspected mark-to-market bugs)
print("\n=== Drops <-5% followed by gains within 5 days ===")
for i in range(len(pv) - 5):
    if pv.iloc[i]["ret"] is None:
        continue
    r = pv.iloc[i]["ret"]
    if not isinstance(r, float):
        continue
    if r < -0.05:
        next_5 = pv.iloc[i + 1:i + 6]["ret"]
        if (next_5 > 0.05).any():
            cum_recovery = (1 + next_5).prod() - 1
            print(f"  {pv.iloc[i]['date'].date()}: {r:.2%}, "
                  f"next-5-day cum: {cum_recovery:.2%}")
