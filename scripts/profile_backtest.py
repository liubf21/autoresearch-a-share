"""Profile a short backtest run to find hot spots."""
import cProfile
import pstats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare import load_features
from backtest import run_backtest
import strategy

features = load_features()
print(f"features: {len(features)} rows, "
      f"{features.index.get_level_values('code').nunique()} stocks, "
      f"{features.index.get_level_values('date').nunique()} dates")

# profile 50 trading days
prof = cProfile.Profile()
prof.enable()
result = run_backtest(
    features=features,
    generate_signals=strategy.generate_signals,
    start_date="2024-01-01",
    end_date="2024-03-15",  # ~50 trading days
    verbose=False,
)
prof.disable()

print(f"\nFinal value: ¥{result['metrics']['final_value']:,.0f}")
print(f"Trading days: {result['metrics']['n_trading_days']}")

stats = pstats.Stats(prof).sort_stats("cumulative")
print("\n=== Top 30 by cumulative time ===")
stats.print_stats(30)

print("\n=== Top 20 by total time (self time) ===")
stats.sort_stats("tottime").print_stats(20)
