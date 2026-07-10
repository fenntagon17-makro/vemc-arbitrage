from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Files
# ============================================================

BACKTEST_FILE = Path("reports/tables/backtest_results.csv")

REPORT_FOLDER = Path("reports/tables")
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load Results
# ============================================================

df = pd.read_csv(
    BACKTEST_FILE,
    index_col=0,
    parse_dates=True
)

returns = df["NetReturn"].fillna(0)


# ============================================================
# Basic Metrics
# ============================================================

TRADING_DAYS = 252

initial_value = df["Portfolio"].iloc[0]
final_value = df["Portfolio"].iloc[-1]

total_return = (final_value / initial_value - 1) * 100


# ============================================================
# CAGR
# ============================================================

years = len(df) / TRADING_DAYS

cagr = ((final_value / initial_value) ** (1 / years) - 1) * 100


# ============================================================
# Annual Volatility
# ============================================================

annual_volatility = returns.std() * np.sqrt(TRADING_DAYS) * 100


# ============================================================
# Sharpe Ratio
# ============================================================

risk_free_rate = 0.02

daily_rf = risk_free_rate / TRADING_DAYS

excess_returns = returns - daily_rf

if returns.std() == 0:
    sharpe = 0
else:
    sharpe = (
        np.sqrt(TRADING_DAYS)
        * excess_returns.mean()
        / returns.std()
    )


# ============================================================
# Maximum Drawdown
# ============================================================

running_max = df["Portfolio"].cummax()

drawdown = (
    df["Portfolio"]
    -
    running_max
) / running_max

max_drawdown = drawdown.min() * 100


# ============================================================
# Win Rate
# ============================================================

winning_days = (returns > 0).sum()

trading_days = (returns != 0).sum()

if trading_days == 0:
    win_rate = 0
else:
    win_rate = winning_days / trading_days * 100


# ============================================================
# Number of Trades
# ============================================================

number_of_trades = int(df["Trade"].sum())


# ============================================================
# Capacity Analysis
# ============================================================

avg_daily_volume = 5_000_000

aum_levels = [
    1e5,
    5e5,
    1e6,
    5e6,
    1e7,
    5e7,
    1e8
]

capacity = []

for aum in aum_levels:

    impact = np.sqrt(aum / avg_daily_volume)

    capacity.append(
        [
            int(aum),
            round(impact, 4)
        ]
    )

capacity_df = pd.DataFrame(
    capacity,
    columns=[
        "AUM",
        "ImpactScore"
    ]
)

capacity_df.to_csv(
    REPORT_FOLDER / "capacity_analysis.csv",
    index=False
)


# ============================================================
# Performance Table
# ============================================================

metrics = pd.DataFrame({

    "Metric": [

        "Initial Portfolio",

        "Final Portfolio",

        "Total Return (%)",

        "CAGR (%)",

        "Annual Volatility (%)",

        "Sharpe Ratio",

        "Maximum Drawdown (%)",

        "Win Rate (%)",

        "Number of Trades"

    ],

    "Value": [

        round(initial_value, 2),

        round(final_value, 2),

        round(total_return, 2),

        round(cagr, 2),

        round(annual_volatility, 2),

        round(sharpe, 3),

        round(max_drawdown, 2),

        round(win_rate, 2),

        number_of_trades

    ]

})

metrics.to_csv(

    REPORT_FOLDER /

    "performance_metrics.csv",

    index=False

)


# ============================================================
# Print
# ============================================================

print("\n" + "="*60)
print("PERFORMANCE TEAR SHEET")
print("="*60)

print(metrics)

print("\nSaved:")

print("performance_metrics.csv")

print("capacity_analysis.csv")