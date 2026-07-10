from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.vector_ar.vecm import coint_johansen

PRICE_FILE = Path("data/raw/prices.csv")
REPORT_TABLES = Path("reports/tables")
REPORT_FIGURES = Path("reports/figures")
REPORT_TABLES.mkdir(parents=True, exist_ok=True)
REPORT_FIGURES.mkdir(parents=True, exist_ok=True)

def load_prices():
    prices = pd.read_csv(
        PRICE_FILE,
        index_col=0,
        parse_dates=True
    )
    return prices

def run_johansen(prices):
    result = coint_johansen(
        prices,
        det_order=0,
        k_ar_diff=1
    )
    return result

def determine_rank(result):
    trace_stats = result.lr1
    critical_values = result.cvt[:,1]
    rank = 0
    for stat, critical in zip(trace_stats, critical_values):
        if stat > critical:
            rank += 1
    return rank

def save_summary(result):
    summary = pd.DataFrame({
        "Trace Statistic": result.lr1,
        "Critical Value (95%)": result.cvt[:,1],
        "Reject H0": result.lr1 > result.cvt[:,1]
    })
    summary.to_csv(
        REPORT_TABLES / "johansen_summary.csv",
        index=False
    )
    return summary

def save_beta(result, assets):
    beta = pd.DataFrame(
        result.evec,
        index=assets,
        columns=[
            f"Vector {i+1}"
            for i in range(result.evec.shape[1])
        ]
    )
    beta.to_csv(
        REPORT_TABLES / "beta_vectors.csv"
    )
    return beta

def construct_spread(prices, beta):
    first_vector = beta.iloc[:,0]
    spread = prices @ first_vector
    return spread

def plot_spread(spread):
    plt.figure(figsize=(14,6))
    plt.plot(spread)
    plt.axhline(
        spread.mean(),
        linestyle="-"
    )
    plt.title("Cointegrated Spread")
    plt.xlabel("Date")
    plt.ylabel("Spread")
    plt.tight_layout()
    plt.savefig(
        REPORT_FIGURES /
        "cointegrated_spread.png"
    )
    plt.close()

def main():
    prices = load_prices()
    result = run_johansen(prices)
    rank = determine_rank(result)
    summary = save_summary(result)
    beta = save_beta(result, prices.columns)
    spread = construct_spread(prices, beta)
    spread.to_csv(
        REPORT_TABLES /
        "spread.csv"
    )

    plot_spread(spread)
    print()
    print("Johansen Cointegration Results")
    print()
    print(summary)
    print()
    print("Estimated cointegration rank:", rank)
    print()
    print("First hedge vector")
    print(beta.iloc[:,0])
    print()
    print("Files saved")
    print("johansen_summary.csv")
    print("beta_vectors.csv")
    print("spread.csv")
    print("cointegrated_spread.png")

if __name__ == "__main__":

    main()