
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# Paths


PRICE_FILE = Path("data/raw/prices.csv")
VOLUME_FILE = Path("data/raw/volume.csv")

REPORT_FOLDER = Path("reports")
FIGURE_FOLDER = REPORT_FOLDER / "figures"
TABLE_FOLDER = REPORT_FOLDER / "tables"

REPORT_FOLDER.mkdir(exist_ok=True)
FIGURE_FOLDER.mkdir(exist_ok=True)
TABLE_FOLDER.mkdir(exist_ok=True)



# Load Data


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



# Summary


def summary(prices):

    print("\n========== DATA SUMMARY ==========\n")

    print(prices.info())

    print("\nFirst Five Rows\n")

    print(prices.head())

    print("\nMissing Values\n")

    print(prices.isna().sum())


# Returns


def compute_returns(prices):

    returns = prices.pct_change().dropna()

    return returns


# Log Returns

def compute_log_returns(prices):

    log_returns = np.log(prices / prices.shift(1))

    return log_returns.dropna()


# Statistics

def descriptive_statistics(returns):

    stats = returns.describe().T

    stats["Skewness"] = returns.skew()

    stats["Kurtosis"] = returns.kurtosis()

    stats.to_csv(TABLE_FOLDER / "descriptive_statistics.csv")

    return stats


# Correlation

def correlation_matrix(returns):

    corr = returns.corr()

    corr.to_csv(TABLE_FOLDER / "correlation_matrix.csv")

    return corr


# Price Plot

def plot_prices(prices):

    normalized = prices / prices.iloc[0]

    plt.figure(figsize=(14,7))

    for col in normalized.columns:

        plt.plot(
            normalized.index,
            normalized[col],
            label=col
        )

    plt.title("Normalized Prices")

    plt.xlabel("Date")

    plt.ylabel("Normalized Price")

    plt.legend()

    plt.tight_layout()

    plt.savefig(FIGURE_FOLDER / "normalized_prices.png")

    plt.close()


# Return Histogram

def plot_return_distribution(returns):

    plt.figure(figsize=(10,6))

    returns.stack().hist(
        bins=60
    )

    plt.title("Distribution of Daily Returns")

    plt.tight_layout()

    plt.savefig(FIGURE_FOLDER / "return_distribution.png")

    plt.close()


# Main

def main():

    prices, volume = load_data()

    summary(prices)

    returns = compute_returns(prices)

    log_returns = compute_log_returns(prices)

    stats = descriptive_statistics(returns)

    corr = correlation_matrix(returns)

    plot_prices(prices)

    plot_return_distribution(returns)

    print("\nDescriptive Statistics\n")

    print(stats)

    print("\nCorrelation Matrix\n")

    print(corr)

    print("\nAnalysis Complete.")

if __name__ == "__main__":
    main()