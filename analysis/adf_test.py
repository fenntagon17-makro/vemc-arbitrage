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
        "ADF statistic": result[0],
        "p value": result[1],
        "Lags used": result[2],
        "Observations": result[3],
        "Critical values": result[4],
    }


def print_result(asset, result):
    print(asset)
    print(f"ADF statistic : {result['ADF statistic']:.4f}")
    print(f"p value       : {result['p value']:.6f}")
    print("Critical values")

    for key, value in result["Critical values"].items():
        print(f"{key}: {value:.4f}")
    if result["p value"] < 0.05:
        print()
        print("Stationary")
        print()
    else:
        print()
        print("Non-Stationary")
        print()
    print("--")
    print()


def main():
    prices = load_prices()
    returns = prices.pct_change().dropna()
    results = []

    print("ADF test on prices")
    print()

    for asset in prices.columns:
        result = adf(prices[asset])
        print_result(asset, result)
        results.append({
            "Asset": asset,
            "Series": "Price",
            "ADF statistic": result["ADF statistic"],
            "p value": result["p value"],
            "Stationary": result["p value"] < 0.05
        })

    print()
    print("ADF test on returns ")
    print()

    for asset in returns.columns:
        result = adf(returns[asset])
        print_result(asset, result)
        results.append({
            "Asset": asset,
            "Series": "Return",
            "ADF statistic": result["ADF statistic"],
            "p value": result["p value"],
            "Stationary": result["p value"] < 0.05
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_FOLDER / "adf_results.csv",
        index=False
    )

    print()
    print("ADF results are saved to:")
    print()
    print(REPORT_FOLDER / "adf_results.csv")

if __name__ == "__main__":

    main()