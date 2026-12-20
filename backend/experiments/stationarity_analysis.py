
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "backend" / "data" / "research"

OUTPUT_DIR = DATA_DIR / "stationarity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COMMODITIES = ["onion", "potato", "tomato"]

ROLLING_WINDOW = 30
MAX_LAGS = 30
SIGNIFICANCE_LEVEL = 0.05


# ============================================================
# 2. LOAD DAILY PRICE DATA
# ============================================================

def load_commodity_data(commodity):

    file_path = DATA_DIR / f"sambhal_{commodity}_daily.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    # Identify date column
    date_candidates = [
        "date",
        "arrival_date",
        "Date",
        "Arrival_Date"
    ]

    date_col = next(
        (col for col in date_candidates if col in df.columns),
        None
    )

    if date_col is None:
        raise ValueError(
            f"No date column found in {file_path}. "
            f"Available columns: {list(df.columns)}"
        )

    # Identify modal price column
    price_candidates = [
        "modal_price",
        "Modal_Price",
        "price",
        "Price"
    ]

    price_col = next(
        (col for col in price_candidates if col in df.columns),
        None
    )

    if price_col is None:
        raise ValueError(
            f"No modal price column found in {file_path}. "
            f"Available columns: {list(df.columns)}"
        )

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df[price_col] = pd.to_numeric(
        df[price_col],
        errors="coerce"
    )

    df = df.dropna(
        subset=[date_col, price_col]
    )

    df = df[df[price_col] > 0]

    df = df.sort_values(date_col)

    # Retain one observation per date if duplicates exist.
    df = df.groupby(
        date_col,
        as_index=False
    )[price_col].median()

    df = df.rename(
        columns={
            date_col: "date",
            price_col: "modal_price"
        }
    )

    df = df.set_index("date")

    return df


# ============================================================
# 3. PREPARE TRANSFORMATIONS
# ============================================================

def prepare_transformations(price_series):

    transformations = {
        "original_price": price_series,
        "first_difference": price_series.diff(),
        "percentage_change": price_series.pct_change() * 100,
        "log_difference": np.log(price_series).diff()
    }

    return transformations


# ============================================================
# 4. ADF AND KPSS STATIONARITY TESTS
# ============================================================

def run_stationarity_tests(
    series,
    commodity,
    transformation
):

    series = pd.Series(series).dropna().astype(float)

    if len(series) < 50:
        print(
            f"Skipping {commodity} - {transformation}: "
            "insufficient observations."
        )
        return None

    # ADF test
    adf_result = adfuller(
        series,
        regression="c",
        autolag="AIC"
    )

    # KPSS test
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        kpss_result = kpss(
            series,
            regression="c",
            nlags="auto"
        )

    adf_statistic = adf_result[0]
    adf_p_value = adf_result[1]
    adf_lags = adf_result[2]
    adf_observations = adf_result[3]
    adf_critical_values = adf_result[4]

    kpss_statistic = kpss_result[0]
    kpss_p_value = kpss_result[1]
    kpss_lags = kpss_result[2]
    kpss_critical_values = kpss_result[3]

    # ADF: null hypothesis = unit root
    adf_conclusion = (
        "Stationary"
        if adf_p_value < SIGNIFICANCE_LEVEL
        else "Non-stationary"
    )

    # KPSS: null hypothesis = stationary
    kpss_conclusion = (
        "Stationary"
        if kpss_p_value >= SIGNIFICANCE_LEVEL
        else "Non-stationary"
    )

    return {
        "commodity": commodity,
        "transformation": transformation,
        "observations": len(series),

        "adf_statistic": adf_statistic,
        "adf_p_value": adf_p_value,
        "adf_lags_used": adf_lags,
        "adf_observations": adf_observations,

        "adf_critical_1_percent": adf_critical_values["1%"],
        "adf_critical_5_percent": adf_critical_values["5%"],
        "adf_critical_10_percent": adf_critical_values["10%"],

        "adf_conclusion": adf_conclusion,

        "kpss_statistic": kpss_statistic,
        "kpss_p_value": kpss_p_value,
        "kpss_lags_used": kpss_lags,

        "kpss_critical_1_percent": kpss_critical_values["1%"],
        "kpss_critical_5_percent": kpss_critical_values["5%"],
        "kpss_critical_10_percent": kpss_critical_values["10%"],

        "kpss_conclusion": kpss_conclusion
    }


# ============================================================
# 5. ROLLING STATISTICS
# ============================================================

def calculate_rolling_statistics(
    price_series,
    commodity
):

    rolling_mean = price_series.rolling(
        window=ROLLING_WINDOW
    ).mean()

    rolling_std = price_series.rolling(
        window=ROLLING_WINDOW
    ).std()

    rolling_df = pd.DataFrame({
        "date": price_series.index,
        "price": price_series.values,
        "rolling_mean": rolling_mean.values,
        "rolling_std": rolling_std.values
    })

    rolling_df.to_csv(
        OUTPUT_DIR / f"{commodity}_rolling_statistics.csv",
        index=False
    )

    plt.figure(figsize=(13, 6))

    plt.plot(
        price_series.index,
        price_series.values,
        label="Original Price",
        alpha=0.5
    )

    plt.plot(
        rolling_mean.index,
        rolling_mean.values,
        label=f"{ROLLING_WINDOW}-Observation Rolling Mean"
    )

    plt.title(
        f"{commodity.title()} - Rolling Mean"
    )

    plt.xlabel("Date")
    plt.ylabel("Modal Price (₹)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{commodity}_rolling_mean.png",
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(13, 6))

    plt.plot(
        rolling_std.index,
        rolling_std.values,
        label=f"{ROLLING_WINDOW}-Observation Rolling Standard Deviation"
    )

    plt.title(
        f"{commodity.title()} - Rolling Standard Deviation"
    )

    plt.xlabel("Date")
    plt.ylabel("Standard Deviation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{commodity}_rolling_std.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 6. ACF AND PACF ANALYSIS
# ============================================================

def generate_acf_pacf(
    series,
    commodity,
    transformation_name
):

    series = pd.Series(series).dropna().astype(float)

    if len(series) < 100:
        print(
            f"Skipping ACF/PACF for {commodity} "
            f"{transformation_name}: insufficient observations."
        )
        return

    lags = min(
        MAX_LAGS,
        len(series) // 2 - 1
    )

    acf_values = acf(
        series,
        nlags=lags,
        fft=True
    )

    pacf_values = pacf(
        series,
        nlags=lags,
        method="ywm"
    )

    acf_df = pd.DataFrame({
        "lag": range(len(acf_values)),
        "acf": acf_values
    })

    pacf_df = pd.DataFrame({
        "lag": range(len(pacf_values)),
        "pacf": pacf_values
    })

    acf_df.to_csv(
        OUTPUT_DIR / (
            f"{commodity}_{transformation_name}_acf.csv"
        ),
        index=False
    )

    pacf_df.to_csv(
        OUTPUT_DIR / (
            f"{commodity}_{transformation_name}_pacf.csv"
        ),
        index=False
    )

    # ACF plot
    plt.figure(figsize=(11, 5))

    plt.stem(
        range(len(acf_values)),
        acf_values
    )

    plt.title(
        f"{commodity.title()} - "
        f"{transformation_name.replace('_', ' ').title()} ACF"
    )

    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / (
            f"{commodity}_{transformation_name}_acf.png"
        ),
        dpi=300
    )

    plt.close()

    # PACF plot
    plt.figure(figsize=(11, 5))

    plt.stem(
        range(len(pacf_values)),
        pacf_values
    )

    plt.title(
        f"{commodity.title()} - "
        f"{transformation_name.replace('_', ' ').title()} PACF"
    )

    plt.xlabel("Lag")
    plt.ylabel("Partial Autocorrelation")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / (
            f"{commodity}_{transformation_name}_pacf.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# 7. MONTHLY SEASONALITY ANALYSIS
# ============================================================

def calculate_monthly_seasonality(
    price_series,
    commodity
):

    monthly_data = pd.DataFrame({
        "date": price_series.index,
        "modal_price": price_series.values
    })

    monthly_data["month"] = (
        monthly_data["date"].dt.month
    )

    monthly_summary = (
        monthly_data
        .groupby("month")["modal_price"]
        .agg(
            mean_price="mean",
            median_price="median",
            std_price="std",
            observations="count"
        )
        .reset_index()
    )

    monthly_summary.to_csv(
        OUTPUT_DIR / f"{commodity}_monthly_seasonality.csv",
        index=False
    )

    # Monthly average price chart
    plt.figure(figsize=(11, 6))

    plt.plot(
        monthly_summary["month"],
        monthly_summary["mean_price"],
        marker="o"
    )

    plt.xticks(range(1, 13))

    plt.title(
        f"{commodity.title()} - Monthly Average Price"
    )

    plt.xlabel("Month")
    plt.ylabel("Average Modal Price (₹)")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{commodity}_monthly_seasonality.png",
        dpi=300
    )

    plt.close()


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("STATIONARITY AND SEASONALITY ANALYSIS")
    print("=" * 65)

    all_stationarity_results = []

    for commodity in COMMODITIES:

        print(f"\nProcessing: {commodity.upper()}")

        # Load data
        df = load_commodity_data(commodity)

        price_series = df["modal_price"]

        print(
            f"Observations: {len(price_series)}"
        )

        print(
            f"Date range: {price_series.index.min().date()} "
            f"to {price_series.index.max().date()}"
        )

        # Prepare transformations
        transformations = prepare_transformations(
            price_series
        )

        # Run ADF and KPSS for all transformations
        for transformation_name, transformed_series in (
            transformations.items()
        ):

            print(
                f"  Testing: {transformation_name}"
            )

            result = run_stationarity_tests(
                transformed_series,
                commodity.title(),
                transformation_name
            )

            if result is not None:
                all_stationarity_results.append(result)

        # Rolling statistics on original prices
        calculate_rolling_statistics(
            price_series,
            commodity
        )

        # ACF/PACF on original and first-differenced prices
        generate_acf_pacf(
            price_series,
            commodity,
            "original_price"
        )

        generate_acf_pacf(
            transformations["first_difference"],
            commodity,
            "first_difference"
        )

        # Monthly seasonality
        calculate_monthly_seasonality(
            price_series,
            commodity
        )

        print(
            f"Completed: {commodity.upper()}"
        )

    # Save combined stationarity results
    results_df = pd.DataFrame(
        all_stationarity_results
    )

    results_path = (
        OUTPUT_DIR / "stationarity_test_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print(
        f"\nStationarity results saved to:\n{results_path}"
    )

    print(
        f"\nAll outputs saved inside:\n{OUTPUT_DIR}"
    )

    print("\nStationarity summary:")

    if not results_df.empty:

        print(
            results_df[
                [
                    "commodity",
                    "transformation",
                    "adf_p_value",
                    "adf_conclusion",
                    "kpss_p_value",
                    "kpss_conclusion"
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
