
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOG",
    "META",
    "AMZN",
    "AMD",
    "QQQ",
]


DATA_FOLDER = Path("data/raw")
PRICE_FILE = DATA_FOLDER / "prices.csv"
VOLUME_FILE = DATA_FOLDER / "volume.csv"



# Download Data


def download_market_data():

    end_date = date.today()
    start_date = end_date - timedelta(days=365 * 7)

    print("=" * 60)
    print("Downloading historical market data...")
    print("=" * 60)

    raw_data = yf.download(
        TICKERS,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=True,
    )

    return raw_data



# Extract Prices & Volume


def extract_data(raw_data):


    if "Adj Close" in raw_data.columns.levels[0]:
        prices = raw_data["Adj Close"]

    elif "Close" in raw_data.columns.levels[0]:
        prices = raw_data["Close"]

    else:
        raise ValueError("Unable to locate Adjusted Close prices.")

    volume = raw_data["Volume"]

    return prices, volume



# Clean Data


def clean_data(prices, volume):

    prices = prices.ffill().bfill()
    volume = volume.ffill().bfill()

    return prices, volume



# Validate Data


def validate_data(prices, volume):


    missing_assets = [ticker for ticker in TICKERS if ticker not in prices.columns]

    if missing_assets:
        print("Warning,there are missing assets: ",missing_assets)

    price_nan = prices.isna().sum().sum()
    volume_nan = volume.isna().sum().sum()

    print("Missing price values ",price_nan)
    print("Missing volume values: ",volume_nan)

    if price_nan != 0:
        raise ValueError("Price data still contains missing values.")

    if volume_nan != 0:
        raise ValueError("Volume data still contains missing values.")



# Save Data


def save_data(prices, volume):


    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    prices.to_csv(PRICE_FILE)
    volume.to_csv(VOLUME_FILE)

    print("\nFiles have been save successfully")
    print(f"Prices -> ",PRICE_FILE)
    print(f"Volume -> ",VOLUME_FILE)



# Summary


def print_summary(prices):
    """
    Prints a concise download summary.
    """

    print("\n" + "=" * 60)
    print("MARKET DATA DOWNLOAD SUMMARY")
    print("=" * 60)

    print(f"Assets Downloaded : {len(prices.columns)}")
    print(f"Trading Days      : {len(prices)}")
    print(f"Start Date        : {prices.index[0].date()}")
    print(f"End Date          : {prices.index[-1].date()}")

    print("=" * 60)


# ============================================================
# Main
# ============================================================

def main():
    raw_data = download_market_data()

    prices, volume = extract_data(raw_data)

    prices, volume = clean_data(prices, volume)

    validate_data(prices, volume)

    save_data(prices, volume)

    print_summary(prices)


if __name__ == "__main__":
    main()