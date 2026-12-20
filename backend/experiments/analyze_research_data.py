
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# CONFIGURATION
# =========================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data" / "research"

COMMODITIES = ["onion", "potato", "tomato"]
MARKET = "Sambhal"

OUTPUT_DIR = DATA_DIR / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

def load_data(commodity):
    path = DATA_DIR / f"sambhal_{commodity}_daily.csv"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["modal_price"] = pd.to_numeric(
        df["modal_price"], errors="coerce"
    )

    df = df.dropna(subset=["date", "modal_price"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# =========================================================
# DESCRIPTIVE STATISTICS
# =========================================================

def descriptive_statistics(df, commodity):

    prices = df["modal_price"]

    stats = {
        "commodity": commodity.title(),
        "market": MARKET,
        "observations": len(df),
        "start_date": df["date"].min(),
        "end_date": df["date"].max(),
        "mean_price": prices.mean(),
        "median_price": prices.median(),
        "std_deviation": prices.std(),
        "minimum_price": prices.min(),
        "maximum_price": prices.max(),
        "q1": prices.quantile(0.25),
        "q3": prices.quantile(0.75),
        "coefficient_of_variation_percent": (
            prices.std() / prices.mean() * 100
            if prices.mean() != 0 else np.nan
        ),
    }

    return stats


# =========================================================
# OBSERVATION GAP ANALYSIS
# =========================================================

def gap_analysis(df, commodity):

    gaps = df[["date", "modal_price"]].copy()

    gaps["days_since_previous_observation"] = (
        gaps["date"].diff().dt.days
    )

    gaps["year"] = gaps["date"].dt.year

    gap_summary = {
        "commodity": commodity.title(),
        "observations": len(gaps),
        "mean_gap_days": gaps[
            "days_since_previous_observation"
        ].mean(),
        "median_gap_days": gaps[
            "days_since_previous_observation"
        ].median(),
        "maximum_gap_days": gaps[
            "days_since_previous_observation"
        ].max(),
        "gaps_over_3_days": int(
            (gaps["days_since_previous_observation"] > 3).sum()
        ),
        "gaps_over_7_days": int(
            (gaps["days_since_previous_observation"] > 7).sum()
        ),
    }

    gaps.to_csv(
        OUTPUT_DIR / f"{commodity}_observation_gaps.csv",
        index=False,
    )

    return gap_summary


# =========================================================
# MONTHLY PRICE ANALYSIS
# =========================================================

def monthly_analysis(df, commodity):

    monthly = (
        df.assign(
            year=df["date"].dt.year,
            month=df["date"].dt.month,
        )
        .groupby(["year", "month"])
        .agg(
            mean_price=("modal_price", "mean"),
            median_price=("modal_price", "median"),
            minimum_price=("modal_price", "min"),
            maximum_price=("modal_price", "max"),
            observations=("modal_price", "size"),
        )
        .reset_index()
    )

    monthly.to_csv(
        OUTPUT_DIR / f"{commodity}_monthly_statistics.csv",
        index=False,
    )

    seasonal = (
        df.assign(month=df["date"].dt.month)
        .groupby("month")
        .agg(
            mean_price=("modal_price", "mean"),
            median_price=("modal_price", "median"),
            observations=("modal_price", "size"),
        )
        .reset_index()
    )

    seasonal.to_csv(
        OUTPUT_DIR / f"{commodity}_seasonal_statistics.csv",
        index=False,
    )


# =========================================================
# OUTLIER ANALYSIS
# =========================================================

def outlier_analysis(df, commodity):

    q1 = df["modal_price"].quantile(0.25)
    q3 = df["modal_price"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    result = df[["date", "modal_price"]].copy()

    result["is_iqr_outlier"] = (
        (result["modal_price"] < lower)
        | (result["modal_price"] > upper)
    )

    result.to_csv(
        OUTPUT_DIR / f"{commodity}_outlier_analysis.csv",
        index=False,
    )

    return {
        "commodity": commodity.title(),
        "lower_iqr_bound": lower,
        "upper_iqr_bound": upper,
        "outlier_count": int(result["is_iqr_outlier"].sum()),
        "outlier_percentage": (
            result["is_iqr_outlier"].mean() * 100
        ),
    }


# =========================================================
# PRICE VISUALIZATION
# =========================================================

def create_price_plot(df, commodity):

    plt.figure(figsize=(14, 6))

    plt.plot(
        df["date"],
        df["modal_price"],
        linewidth=0.8,
        label="Daily median modal price",
    )

    plt.title(f"{commodity.title()} Price Trend - {MARKET}")
    plt.xlabel("Date")
    plt.ylabel("Price (Rs./Quintal)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{commodity}_price_trend.png",
        dpi=300,
    )

    plt.close()


# =========================================================
# VARIETY ANALYSIS
# =========================================================

def variety_analysis():

    path = DATA_DIR / "sambhal_cleaned_source_rows.csv"

    if not path.exists():
        print("Cleaned source rows unavailable; skipping variety analysis.")
        return

    df = pd.read_csv(path, low_memory=False)

    df["market"] = df["market"].astype("string").str.strip()

    df = df[
        df["market"].str.casefold() == MARKET.casefold()
    ].copy()

    result = (
        df.groupby(["commodity", "variety"], dropna=False)
        .agg(
            source_rows=("modal_price", "size"),
            median_price=("modal_price", "median"),
            mean_price=("modal_price", "mean"),
        )
        .reset_index()
    )

    result.to_csv(
        OUTPUT_DIR / "variety_statistics.csv",
        index=False,
    )


# =========================================================
# MAIN
# =========================================================

def main():

    descriptive_results = []
    gap_results = []
    outlier_results = []

    for commodity in COMMODITIES:

        print(f"\nAnalysing {commodity.title()}...")

        df = load_data(commodity)

        descriptive_results.append(
            descriptive_statistics(df, commodity)
        )

        gap_results.append(
            gap_analysis(df, commodity)
        )

        outlier_results.append(
            outlier_analysis(df, commodity)
        )

        monthly_analysis(df, commodity)

        create_price_plot(df, commodity)

        print(f"Observations: {len(df)}")
        print(f"Date range: {df['date'].min()} to {df['date'].max()}")

    pd.DataFrame(descriptive_results).to_csv(
        OUTPUT_DIR / "descriptive_statistics.csv",
        index=False,
    )

    pd.DataFrame(gap_results).to_csv(
        OUTPUT_DIR / "observation_gap_summary.csv",
        index=False,
    )

    pd.DataFrame(outlier_results).to_csv(
        OUTPUT_DIR / "outlier_summary.csv",
        index=False,
    )

    variety_analysis()

    print("\nEDA COMPLETED")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
