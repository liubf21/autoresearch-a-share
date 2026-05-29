"""Inspect actual trades executed on 2020-02-03 in the full backtest."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from prepare import load_features
from backtest import run_backtest
import strategy

features = load_features()
result = run_backtest(
    features=features,
    generate_signals=strategy.generate_signals,
    start_date="2020-01-01",
    end_date="2020-02-10",
    verbose=False,
)

trades = pd.DataFrame(result["trades"])
trades["date"] = pd.to_datetime(trades["date"])

feb3 = trades[trades["date"] == pd.Timestamp("2020-02-03")]
print(f"Feb 3 trades: {len(feb3)} ({(feb3['side']=='buy').sum()} buys, {(feb3['side']=='sell').sum()} sells)")
print("\nFeb 3 trades detail:")
print(feb3.sort_values(["side", "price"]).to_string(index=False))

print("\n=== Feb 3 OHLC data for traded codes ===")
feb3_data = features.xs(pd.Timestamp("2020-02-03"), level="date")
for code in feb3["code"].unique():
    if code in feb3_data.index:
        row = feb3_data.loc[code]
        print(f"  {code}: open={row['open']:.3f}, close={row['close']:.3f}, "
              f"pct={row['pct_change']:.2f}, vol={row['volume']:.0f}")
    else:
        print(f"  {code}: NOT IN FEB3 FEATURES")
