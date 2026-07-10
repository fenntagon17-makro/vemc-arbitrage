"""
Augmented Dickey-Fuller (ADF) Test Module

Checks stationarity of:
1. Price series
2. Return series
"""
from pathlib import Path

REPORT_FOLDER = Path("reports/tables")
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

from pathlib import Path

import pandas as pd

from statsmodels.tsa.stattools import adfuller


PRICE_FILE = Path("data/raw/prices.csv")


def load_prices():

    prices = pd.read_csv(
        PRICE_FILE,
        index_col=0,
        parse_dates=True
    )

    return prices


def adf(series):

    result = adfuller(series)

    return {
        "ADF Statistic": result[0],
        "p-value": result[1],
        "Lags Used": result[2],
        "Observations": result[3],
        "Critical Values": result[4],
    }


def print_result(asset, result):

    print("\n" + "=" * 60)

    print(asset)

    print("=" * 60)

    print(f"ADF Statistic : {result['ADF Statistic']:.4f}")

    print(f"p-value       : {result['p-value']:.6f}")

    print("Critical Values")

    for key, value in result["Critical Values"].items():

        print(f"{key}: {value:.4f}")

    if result["p-value"] < 0.05:

        print("\nStationary")

    else:

        print("\nNon-Stationary")


def main():

    prices = load_prices()
    returns = prices.pct_change().dropna()

    results = []

    print("\n")
    print("#" * 60)
    print("ADF TEST ON PRICES")
    print("#" * 60)

    for asset in prices.columns:

        result = adf(prices[asset])

        print_result(asset, result)

        results.append({
            "Asset": asset,
            "Series": "Price",
            "ADF Statistic": result["ADF Statistic"],
            "p-value": result["p-value"],
            "Stationary": result["p-value"] < 0.05
        })

    print("\n")
    print("#" * 60)
    print("ADF TEST ON RETURNS")
    print("#" * 60)

    for asset in returns.columns:

        result = adf(returns[asset])

        print_result(asset, result)

        results.append({
            "Asset": asset,
            "Series": "Return",
            "ADF Statistic": result["ADF Statistic"],
            "p-value": result["p-value"],
            "Stationary": result["p-value"] < 0.05
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_FOLDER / "adf_results.csv",
        index=False
    )

    print("\nADF results saved to:")
    print(REPORT_FOLDER / "adf_results.csv")


if __name__ == "__main__":

    main()