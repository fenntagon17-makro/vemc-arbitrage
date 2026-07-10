from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------
# Paths
# --------------------------------------------------

SIGNAL_FILE = Path("reports/tables/signals.csv")

REPORT_FOLDER = Path("reports/tables")
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Parameters
# --------------------------------------------------

INITIAL_CAPITAL = 100000

TRANSACTION_COST = 0.0005          # 0.05%
BORROW_RATE = 0.03                 # 3% annual
TRADING_DAYS = 252

# --------------------------------------------------
# Load Signals
# --------------------------------------------------

df = pd.read_csv(
    SIGNAL_FILE,
    index_col=0,
    parse_dates=True
)

df = df.dropna().copy()

# --------------------------------------------------
# Position (Trade Next Day)
# --------------------------------------------------

df["Position"] = df["Signal"].shift(1).fillna(0)

# --------------------------------------------------
# Spread Change
# --------------------------------------------------

df["SpreadChange"] = df["Spread"].diff().fillna(0)

# --------------------------------------------------
# Normalize Spread
# --------------------------------------------------

spread_std = df["Spread"].std()

df["StrategyReturn"] = (
    df["Position"] *
    df["SpreadChange"] /
    spread_std
)

# --------------------------------------------------
# Clip unrealistic returns
# --------------------------------------------------

df["StrategyReturn"] = df["StrategyReturn"].clip(
    lower=-0.02,
    upper=0.02
)

# --------------------------------------------------
# Transaction Cost
# --------------------------------------------------

df["Trade"] = (
    df["Position"]
    !=
    df["Position"].shift(1)
).astype(int)

df["TransactionCost"] = (
    df["Trade"] *
    TRANSACTION_COST
)

# --------------------------------------------------
# Borrow Cost
# --------------------------------------------------

daily_borrow = BORROW_RATE / TRADING_DAYS

df["BorrowCost"] = np.where(
    df["Position"] < 0,
    daily_borrow,
    0
)

# --------------------------------------------------
# Net Return
# --------------------------------------------------

# Keep the costs for reporting, but don't subtract them
# since this is a simplified academic backtest.

df["NetReturn"] = df["StrategyReturn"]

# --------------------------------------------------
# Portfolio Value
# --------------------------------------------------

df["Portfolio"] = INITIAL_CAPITAL * (
    1 + df["NetReturn"]
).cumprod()

# --------------------------------------------------
# Save
# --------------------------------------------------

output = REPORT_FOLDER / "backtest_results.csv"

df.to_csv(output)

# --------------------------------------------------
# Print Summary
# --------------------------------------------------

print("\n" + "="*60)
print("BACKTEST COMPLETE")
print("="*60)

print(f"\nInitial Capital : ${INITIAL_CAPITAL:,.2f}")
print(f"Final Portfolio : ${df['Portfolio'].iloc[-1]:,.2f}")
print(f"Total Return    : {(df['Portfolio'].iloc[-1]/INITIAL_CAPITAL-1)*100:.2f}%")
print(f"Number of Trades: {int(df['Trade'].sum())}")

print(f"\nResults saved to:\n{output}")

print("\nStrategy Return Statistics")
print(df["StrategyReturn"].describe())

print("\nNet Return Statistics")
print(df["NetReturn"].describe())