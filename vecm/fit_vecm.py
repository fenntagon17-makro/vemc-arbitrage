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
        columns=["Adjustment speed"]
    )
    alpha.to_csv(
        REPORT_FOLDER / "alpha.csv"
    )
    return alpha

def save_beta(result, assets):
    beta = pd.DataFrame(
        result.beta,
        index=assets,
        columns=["Cointegration vector"]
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

    print()
    print("VECM results")
    print()
    print()
    print("Alpha (adjustment speeds)\n")
    print(alpha)
    print()
    print("Beta (cointegrating vector)\n")
    print(beta)
    print()
    print("Saved:")
    print("alpha.csv")
    print("vecm_beta.csv")

if __name__ == "__main__":

    main()