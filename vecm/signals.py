from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------------
# Paths
# -------------------------------------------------------

SPREAD_FILE = Path("reports/tables/spread.csv")

REPORT_TABLES = Path("reports/tables")
REPORT_FIGURES = Path("reports/figures")

REPORT_TABLES.mkdir(parents=True, exist_ok=True)
REPORT_FIGURES.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# Load Spread
# -------------------------------------------------------

def load_spread():

    spread = pd.read_csv(
        SPREAD_FILE,
        index_col=0,
        parse_dates=True
    )

    spread.columns = ["Spread"]

    # Convert "(1.23+0j)" -> 1.23
    spread["Spread"] = (
        spread["Spread"]
        .apply(complex)      # string -> complex
        .apply(lambda x: x.real)  # keep only the real part
    )

    return spread

# -------------------------------------------------------
# Indicators
# -------------------------------------------------------

def calculate_indicators(df):

    window = 30

    df["Mean"] = df["Spread"].rolling(window).mean()

    df["Std"] = df["Spread"].rolling(window).std()

    df["ZScore"] = (
        df["Spread"] - df["Mean"]
    ) / df["Std"]

    return df


# -------------------------------------------------------
# Generate Signals
# -------------------------------------------------------

def generate_signals(df):

    signal = []

    position = 0

    for z in df["ZScore"]:

        if pd.isna(z):

            signal.append(0)

            continue

        if position == 0:

            if z > 2:

                position = -1

            elif z < -2:

                position = 1

        else:

            if abs(z) < 0.5:

                position = 0

        signal.append(position)

    df["Signal"] = signal

    return df


# -------------------------------------------------------
# Plot
# -------------------------------------------------------

def plot_zscore(df):

    plt.figure(figsize=(14,6))

    plt.plot(df.index, df["ZScore"])

    plt.axhline(2, color="red", linestyle="--")

    plt.axhline(-2, color="green", linestyle="--")

    plt.axhline(0, color="black")

    plt.title("Spread Z-Score")

    plt.tight_layout()

    plt.savefig(
        REPORT_FIGURES /
        "zscore.png"
    )

    plt.close()


# -------------------------------------------------------
# Save
# -------------------------------------------------------

def save(df):

    df.to_csv(
        REPORT_TABLES /
        "signals.csv"
    )


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def main():

    df = load_spread()

    df = calculate_indicators(df)

    df = generate_signals(df)

    save(df)

    plot_zscore(df)

    print("\n")
    print("="*60)
    print("Signal Generation Complete")
    print("="*60)

    print(df.tail())

    print("\nSaved")

    print("signals.csv")

    print("zscore.png")


if __name__ == "__main__":

    main()