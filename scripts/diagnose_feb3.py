"""Reconstruct holdings on 2020-01-23 and check their fate on 2020-02-03."""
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

# all trades up to 2020-01-23
up_to_jan23 = trades[trades["date"] <= "2020-01-23"]
print(f"Trades through 2020-01-23: {len(up_to_jan23)}")

# replay to compute holdings as of 2020-01-23 close
holdings = {}
for _, t in up_to_jan23.iterrows():
    code = t["code"]
    shares = t["shares"]
    if t["side"] == "buy":
        holdings[code] = holdings.get(code, 0) + shares
    else:
        holdings[code] = holdings.get(code, 0) - shares
        if holdings[code] <= 0:
            holdings.pop(code, None)
print(f"\nReconstructed holdings @ 2020-01-23 close: {len(holdings)} positions")

# check what each holding looks like on Jan 23 close vs Feb 3 close
feb3 = pd.Timestamp("2020-02-03")
jan23 = pd.Timestamp("2020-01-23")
feb3_data = features.xs(feb3, level="date")
jan23_data = features.xs(jan23, level="date")

rows = []
for code, shares in holdings.items():
    p_jan23 = jan23_data.loc[code, "close"] if code in jan23_data.index else None
    p_feb3 = feb3_data.loc[code, "close"] if code in feb3_data.index else None
    feb3_pct = feb3_data.loc[code, "pct_change"] if code in feb3_data.index else None
    rows.append({
        "code": code, "shares": shares,
        "close_0123": p_jan23, "close_0203": p_feb3,
        "ret": (p_feb3 / p_jan23 - 1) if (p_jan23 and p_feb3) else None,
        "feb3_pct": feb3_pct,
        "in_feb3_features": code in feb3_data.index,
    })

df = pd.DataFrame(rows)
df["value_0123"] = df["close_0123"] * df["shares"]
df["value_0203"] = df["close_0203"].fillna(0) * df["shares"]
print("\nHolding details (sorted by Jan23→Feb3 ret):")
print(df.sort_values("ret", na_position="first").to_string(index=False))

print(f"\nMissing on Feb 3: {(~df['in_feb3_features']).sum()} / {len(df)}")
print(f"Total value Jan 23: {df['value_0123'].sum():,.0f}")
print(f"Total value Feb 3 (missing=0): {df['value_0203'].sum():,.0f}")
print(f"Implied return: {df['value_0203'].sum() / df['value_0123'].sum() - 1:.2%}")
