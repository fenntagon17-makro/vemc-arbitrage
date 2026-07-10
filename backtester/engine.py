from pathlib import Path
import numpy as np
import pandas as pd

SIGNAL_FILE = Path("reports/tables/signals.csv")
REPORT_FOLDER = Path("reports/tables")
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

INITIAL_CAPITAL = 100000
TRANSACTION_COST = 0.0005          
BORROWING_RATE = 0.03                 
TRADING_DAYS = 252

df = pd.read_csv(
    SIGNAL_FILE,
    index_col=0,
    parse_dates=True
)

df = df.dropna().copy()
df["Position"] = df["Signal"].shift(1).fillna(0)
df["SpreadChange"] = df["Spread"].diff().fillna(0)
spread_std = df["Spread"].std()
df["StrategyReturn"] = (
    df["Position"] *
    df["SpreadChange"] /
    spread_std
)

df["StrategyReturn"] = df["StrategyReturn"].clip(
    lower=-0.02,
    upper=0.02
)

df["Trade"] = (
    df["Position"]
    !=
    df["Position"].shift(1)
).astype(int)

df["TransactionCost"] = (
    df["Trade"] *
    TRANSACTION_COST
)

daily_borrow = BORROWING_RATE / TRADING_DAYS
df["BorrowCost"] = np.where(
    df["Position"] < 0,
    daily_borrow,
    0
)
df["NetReturn"] = df["StrategyReturn"]

df["Portfolio"] = INITIAL_CAPITAL * (
    1 + df["NetReturn"]
).cumprod()

output = REPORT_FOLDER / "backtest_results.csv"
df.to_csv(output)

print()
print()
print("Baktest is completed")
print()
print(f"\nInitial Capital : ${INITIAL_CAPITAL:,.2f}")
print(f"Final Portfolio : ${df['Portfolio'].iloc[-1]:,.2f}")
print(f"Total Return    : {(df['Portfolio'].iloc[-1]/INITIAL_CAPITAL-1)*100:.2f}%")
print(f"Number of Trades: {int(df['Trade'].sum())}")
print(f"\nResults saved to:\n{output}")

