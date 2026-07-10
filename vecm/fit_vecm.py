"""
Vector Error Correction Model (VECM)

This module:
1. Loads price data
2. Fits a VECM using the cointegration rank
3. Extracts alpha (speed of adjustment)
4. Extracts beta (cointegrating vectors)
5. Saves the results
"""

from pathlib import Path

import pandas as pd

from statsmodels.tsa.vector_ar.vecm import VECM


PRICE_FILE = Path("data/raw/prices.csv")

REPORT_FOLDER = Path("reports/tables")
REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


def load_prices():

    return pd.read_csv(
        PRICE_FILE,
        index_col=0,
        parse_dates=True
    )


def fit_vecm(prices):

    model = VECM(
        prices,
        k_ar_diff=1,
        coint_rank=1,
        deterministic="co"
    )

    return model.fit()


def save_alpha(result, assets):

    alpha = pd.DataFrame(
        result.alpha,
        index=assets,
        columns=["Adjustment Speed"]
    )

    alpha.to_csv(
        REPORT_FOLDER / "alpha.csv"
    )

    return alpha


def save_beta(result, assets):

    beta = pd.DataFrame(
        result.beta,
        index=assets,
        columns=["Cointegration Vector"]
    )

    beta.to_csv(
        REPORT_FOLDER / "vecm_beta.csv"
    )

    return beta


def main():

    prices = load_prices()

    result = fit_vecm(prices)

    alpha = save_alpha(result, prices.columns)

    beta = save_beta(result, prices.columns)

    print("\n")
    print("="*60)
    print("VECM Results")
    print("="*60)

    print("\nAlpha (Adjustment Speeds)\n")
    print(alpha)

    print("\nBeta (Cointegrating Vector)\n")
    print(beta)

    print("\nSaved:")
    print("alpha.csv")
    print("vecm_beta.csv")


if __name__ == "__main__":

    main()