
from pathlib import Path
import pandas as pd

# =========================================================
# CONFIGURATION
# =========================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent

SOURCE_DIR = PROJECT_DIR / "data"

OUTPUT_DIR = BACKEND_DIR / "data" / "research"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)
CHUNK_SIZE = 250_000

TARGET_STATE = "Uttar Pradesh"
TARGET_DISTRICT = "Sambhal"

TARGET_COMMODITIES = ["Onion", "Potato", "Tomato"]

# Keep these market identities separate until verified.
TARGET_MARKETS = ["Sambhal", "Sambhal APMC"]

SOURCE_OUTPUT = OUTPUT_DIR / "sambhal_source_rows.csv"

# =========================================================
# HELPERS
# =========================================================

def normalize_columns(df):
    df.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in df.columns
    ]
    return df


def clean_text(series):
    return series.astype("string").str.strip()


def matches(series, value):
    return (
        clean_text(series)
        .str.casefold()
        == value.casefold()
    )


def discover_source_files():
    files = []

    for year in YEARS:
        path = SOURCE_DIR / f"{year}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing source file: {path}")

        files.append(path)

    return files


# =========================================================
# STEP 1: EXTRACT SAMBHAL DISTRICT RECORDS
# =========================================================

def extract_source_data():
    if SOURCE_OUTPUT.exists():
        SOURCE_OUTPUT.unlink()

    required_columns = {
        "state",
        "district",
        "market",
        "commodity",
        "variety",
        "grade",
        "arrival_date",
        "min_price",
        "max_price",
        "modal_price",
    }

    total_source_rows = 0
    total_selected_rows = 0
    first_write = True

    for file_path in discover_source_files():

        print(f"\nReading: {file_path.name}")

        header = pd.read_csv(file_path, nrows=0)
        normalized_header = {
            str(column).strip().lower().replace(" ", "_"): column
            for column in header.columns
        }

        missing = required_columns - set(normalized_header)

        if missing:
            raise ValueError(
                f"{file_path.name} is missing columns: {sorted(missing)}"
            )

        usecols = list(normalized_header.values())

        for chunk in pd.read_csv(
            file_path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            total_source_rows += len(chunk)
            chunk = normalize_columns(chunk)

            state_mask = matches(chunk["state"], TARGET_STATE)
            district_mask = matches(chunk["district"], TARGET_DISTRICT)

            commodity_mask = clean_text(chunk["commodity"]).str.casefold().isin(
                [item.casefold() for item in TARGET_COMMODITIES]
            )

            selected = chunk.loc[
                state_mask & district_mask & commodity_mask
            ].copy()

            if selected.empty:
                continue

            selected["source_year"] = int(file_path.stem)

            # Source dates are YYYY-MM-DD, as verified from the CSV sample.
            selected["parsed_date"] = pd.to_datetime(
                selected["arrival_date"].astype("string").str.strip(),
                format="%Y-%m-%d",
                errors="coerce",
            )

            for column in ["min_price", "max_price", "modal_price"]:
                selected[column] = pd.to_numeric(
                    selected[column].astype("string").str.replace(
                        ",", "", regex=False
                    ),
                    errors="coerce",
                )

            total_selected_rows += len(selected)

            selected.to_csv(
                SOURCE_OUTPUT,
                mode="w" if first_write else "a",
                header=first_write,
                index=False,
            )

            first_write = False

        print(f"Completed {file_path.name}")

    print("\nExtraction completed.")
    print(f"Total source rows scanned: {total_source_rows:,}")
    print(f"Sambhal district commodity rows: {total_selected_rows:,}")
    print(f"Saved to: {SOURCE_OUTPUT}")

    if first_write:
        raise RuntimeError(
            "No matching Sambhal district records found. "
            "Check the state/district names in the source data."
        )


# =========================================================
# STEP 2: CLEAN AND VALIDATE EXTRACTED RECORDS
# =========================================================

def load_and_clean():
    print("\nLoading extracted Sambhal records...")

    df = pd.read_csv(SOURCE_OUTPUT, low_memory=False)

    original_count = len(df)

    df["parsed_date"] = pd.to_datetime(
        df["parsed_date"], errors="coerce"
    )

    df["modal_price"] = pd.to_numeric(
        df["modal_price"], errors="coerce"
    )

    invalid_dates = int(df["parsed_date"].isna().sum())

    invalid_prices = int(
        (df["modal_price"].isna() | (df["modal_price"] <= 0)).sum()
    )

    df = df.dropna(
        subset=[
            "state",
            "district",
            "market",
            "commodity",
            "parsed_date",
            "modal_price",
        ]
    )

    df = df[df["modal_price"] > 0].copy()

    # Preserve original variety and grade values.
    df["market"] = clean_text(df["market"])
    df["commodity"] = clean_text(df["commodity"])
    df["variety"] = clean_text(df["variety"]).fillna("Unknown")
    df["grade"] = clean_text(df["grade"]).fillna("Unknown")

    # Exact duplicate source rows are removed.
    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=[
            "state",
            "district",
            "market",
            "commodity",
            "variety",
            "grade",
            "parsed_date",
            "modal_price",
            "min_price",
            "max_price",
        ]
    )

    duplicate_rows = before_duplicates - len(df)

    # Save cleaned observations for traceability.
    df.to_csv(
        OUTPUT_DIR / "sambhal_cleaned_source_rows.csv",
        index=False,
    )

    quality = pd.DataFrame([{
        "original_extracted_rows": original_count,
        "invalid_dates": invalid_dates,
        "invalid_or_nonpositive_modal_prices": invalid_prices,
        "exact_duplicate_rows_removed": duplicate_rows,
        "final_cleaned_rows": len(df),
        "start_date": df["parsed_date"].min(),
        "end_date": df["parsed_date"].max(),
    }])

    quality.to_csv(
        OUTPUT_DIR / "data_quality_summary.csv",
        index=False,
    )

    print("\nData cleaning summary:")
    print(quality.to_string(index=False))

    return df


# =========================================================
# STEP 3: MARKET AND COMMODITY COVERAGE
# =========================================================

def create_coverage_reports(df):

    coverage = (
        df.assign(year=df["parsed_date"].dt.year)
        .groupby(
            ["market", "commodity", "year"],
            dropna=False,
        )
        .agg(
            source_rows=("modal_price", "size"),
            unique_dates=("parsed_date", "nunique"),
            first_date=("parsed_date", "min"),
            last_date=("parsed_date", "max"),
        )
        .reset_index()
        .sort_values(["market", "commodity", "year"])
    )

    coverage.to_csv(
        OUTPUT_DIR / "market_commodity_year_coverage.csv",
        index=False,
    )

    varieties = (
        df.groupby(
            ["market", "commodity", "variety"],
            dropna=False,
        )
        .agg(
            source_rows=("modal_price", "size"),
            median_price=("modal_price", "median"),
            min_price=("modal_price", "min"),
            max_price=("modal_price", "max"),
        )
        .reset_index()
        .sort_values(["market", "commodity", "variety"])
    )

    varieties.to_csv(
        OUTPUT_DIR / "variety_coverage.csv",
        index=False,
    )

    market_names = (
        df.groupby("market")
        .agg(
            source_rows=("modal_price", "size"),
            first_date=("parsed_date", "min"),
            last_date=("parsed_date", "max"),
            commodities=("commodity", lambda x: ", ".join(sorted(set(x)))),
        )
        .reset_index()
        .sort_values("market")
    )

    market_names.to_csv(
        OUTPUT_DIR / "market_names.csv",
        index=False,
    )


# =========================================================
# STEP 4: DAILY DATASET CREATION
# =========================================================

def create_daily_datasets(df):

    # Initially generate daily datasets for every market in Sambhal
    # district, so that market identity can be investigated.
    grouped = (
        df.groupby(
            ["market", "commodity", "parsed_date"],
            dropna=False,
        )
        .agg(
            modal_price=("modal_price", "median"),
            min_observed_price=("modal_price", "min"),
            max_observed_price=("modal_price", "max"),
            source_rows=("modal_price", "size"),
            varieties=(
                "variety",
                lambda x: " | ".join(sorted(set(x.dropna().astype(str)))),
            ),
            grades=(
                "grade",
                lambda x: " | ".join(sorted(set(x.dropna().astype(str)))),
            ),
        )
        .reset_index()
        .rename(columns={"parsed_date": "date"})
        .sort_values(["market", "commodity", "date"])
    )

    grouped["days_since_previous_observation"] = (
        grouped.groupby(["market", "commodity"])["date"]
        .diff()
        .dt.days
    )

    # Save combined daily data.
    grouped.to_csv(
        OUTPUT_DIR / "sambhal_all_markets_daily.csv",
        index=False,
    )

    # Separate market and commodity files.
    for market in TARGET_MARKETS:
        for commodity in TARGET_COMMODITIES:

            subset = grouped[
                matches(grouped["market"], market)
                & matches(grouped["commodity"], commodity)
            ].copy()

            if subset.empty:
                print(f"No records: {market} - {commodity}")
                continue

            safe_market = market.lower().replace(" ", "_")

            output_file = (
                OUTPUT_DIR /
                f"{safe_market}_{commodity.lower()}_daily.csv"
            )

            subset.to_csv(output_file, index=False)

            print(
                f"Created {output_file.name}: "
                f"{len(subset)} daily observations"
            )


# =========================================================
# MAIN
# =========================================================

def main():
    print("=" * 60)
    print("MANDI PRICE INTELLIGENCE - RESEARCH DATA PIPELINE")
    print("=" * 60)

    extract_source_data()

    df = load_and_clean()

    create_coverage_reports(df)

    create_daily_datasets(df)

    print("\n" + "=" * 60)
    print("RESEARCH DATA PREPARATION COMPLETED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
