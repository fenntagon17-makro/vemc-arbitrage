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

def download_market_data():
    end_date = date.today()
    start_date = end_date - timedelta(days=365 * 7)
    print()
    print("Downloading the historical market data")
    print()
    raw_data = yf.download(
        TICKERS,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=True,
    )
    return raw_data

def extract_data(raw_data):
    if "Adj close" in raw_data.columns.levels[0]:
        prices = raw_data["Adj close"]
    elif "close" in raw_data.columns.levels[0]:
        prices = raw_data["close"]
    else:
        raise ValueError("Unable to find the adjusted close prices.")
    volume = raw_data["Volume"]
    return prices, volume

def clean_data(prices, volume):
    prices = prices.ffill().bfill()
    volume = volume.ffill().bfill()
    return prices, volume

def validate_data(prices, volume):
    missing_assets = [ticker for ticker in TICKERS if ticker not in prices.columns]
    if missing_assets:
        print("There are some missing assets: " ,missing_assets)
    price_nan = prices.isna().sum().sum()
    volume_nan = volume.isna().sum().sum()
    print("Missing price values ",price_nan)
    print("Missing volume values: ",volume_nan)
    if price_nan != 0:
        raise ValueError("Price data contains some missing values.")
    if volume_nan != 0:
        raise ValueError("Volume data contains some missing values.")
    
def save_data(prices, volume):
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)
    prices.to_csv(PRICE_FILE)
    volume.to_csv(VOLUME_FILE)
    print()
    print("Files have been save successfully")
    print(f"Prices -> ",PRICE_FILE)
    print(f"Volume -> ",VOLUME_FILE)

def print_summary(prices):
    print()
    print("Market data download summary")
    print()
    print(f"Assets downloaded : {len(prices.columns)}")
    print(f"Trading days : {len(prices)}")
    print(f"Start date : {prices.index[0].date()}")
    print(f"End date : {prices.index[-1].date()}")
    print()

def main():
    raw_data = download_market_data()
    prices, volume = extract_data(raw_data)
    prices, volume = clean_data(prices, volume)
    validate_data(prices, volume)
    save_data(prices, volume)
    print_summary(prices)

if __name__ == "__main__":
    main()