from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRICE_FILE = Path("data/raw/prices.csv")
VOLUME_FILE = Path("data/raw/volume.csv")
REPORT_FOLDER = Path("reports")
FIGURE_FOLDER = REPORT_FOLDER / "figures"
TABLE_FOLDER = REPORT_FOLDER / "tables"
REPORT_FOLDER.mkdir(exist_ok=True)
FIGURE_FOLDER.mkdir(exist_ok=True)
TABLE_FOLDER.mkdir(exist_ok=True)

def load_data():
    prices = pd.read_csv(
        PRICE_FILE,
        index_col=0,
        parse_dates=True
    )
    volume = pd.read_csv(
        VOLUME_FILE,
        index_col=0,
        parse_dates=True
    )
    return prices, volume

def summary(prices):
    print()
    print("Data summary")
    print()
    print(prices.info())
    print()
    print("First five rows")
    print()
    print(prices.head())
    print()
    print("Missing Values")
    print()
    print(prices.isna().sum())

def compute_returns(prices): 
    returns = prices.pct_change().dropna()
    return returns

def compute_log_returns(prices):
    log_returns = np.log(prices / prices.shift(1))
    return log_returns.dropna()

def descriptive_statistics(returns):
    stats = returns.describe().T
    stats["skewness"] = returns.skew()
    stats["kurtosis"] = returns.kurtosis()
    stats.to_csv(TABLE_FOLDER / "descriptive_statistics.csv")
    return stats

def correlation_matrix(returns):
    corr = returns.corr()
    corr.to_csv(TABLE_FOLDER / "correlation_matrix.csv")
    return corr

def plot_prices(prices):
    normalized = prices / prices.iloc[0]
    plt.figure(figsize=(14,7))
    for col in normalized.columns:
        plt.plot(
            normalized.index,
            normalized[col],
            label=col
        )
    plt.title("Normalized prices")
    plt.xlabel("Date")
    plt.ylabel("Normalized price")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "normalized_prices.png")
    plt.close()

def plot_return_distribution(returns):
    plt.figure(figsize=(10,6))
    returns.stack().hist(
        bins=60
    )
    plt.title("Distribution of daily returns")
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / "return_distribution.png")
    plt.close()

def main():
    prices, volume = load_data()
    summary(prices)
    returns = compute_returns(prices)
    log_returns = compute_log_returns(prices)
    stats = descriptive_statistics(returns)
    corr = correlation_matrix(returns)
    plot_prices(prices)
    plot_return_distribution(returns)
    print()
    print("Descriptive statistics\n")
    print()
    print(stats)
    print()
    print("Correlation matrix")
    print()
    print(corr)
    print()
    print("Analysis is completed")

if __name__ == "__main__":
    main()