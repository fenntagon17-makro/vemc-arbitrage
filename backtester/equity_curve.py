import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load backtest results
results = pd.read_csv(
    "reports/tables/backtest_results.csv",
    index_col=0,
    parse_dates=True
)

# Plot portfolio value
plt.figure(figsize=(12,6))
plt.plot(results.index, results["Portfolio"], linewidth=2)

plt.title("Portfolio Equity Curve")
plt.xlabel("Date")
plt.ylabel("Portfolio Value ($)")
plt.grid(True)

Path("reports/figures").mkdir(parents=True, exist_ok=True)

plt.tight_layout()
plt.savefig("reports/figures/equity_curve.png", dpi=300)
plt.show()

print("Saved:")
print("equity_curve.png")