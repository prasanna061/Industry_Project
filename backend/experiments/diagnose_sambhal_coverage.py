
from pathlib import Path

import pandas as pd


# Use raw strings for Windows paths
INPUT_DIR = Path(r"C:\Users\mayan\Coding\mandi-price-intelligence-ui\data")
OUTPUT_DIR = Path("backend/data/processed_sambhal")

CHUNKSIZE = 250_000

COMMODITIES = {"onion", "potato", "tomato"}

REQUIRED_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Arrival_Date",
    "Modal_Price",
]


def clean_text(series):
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    yearly_results = []
    market_results = []
    district_results = []

    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    for year in range(2019, 2027):

        path = INPUT_DIR / f"{year}.csv"

        if not path.exists():
            print(f"Missing: {path}")
            continue

        print(f"\nScanning {path.name}...")

        year_rows = 0

        for chunk in pd.read_csv(
            path,
            chunksize=CHUNKSIZE,
            low_memory=False,
            encoding="utf-8",
            on_bad_lines="warn",
        ):

            chunk.columns = chunk.columns.str.strip()

            missing = [
                col for col in REQUIRED_COLUMNS
                if col not in chunk.columns
            ]

            if missing:
                raise ValueError(
                    f"{path.name} missing columns: {missing}"
                )

            # Normalize text columns
            state = clean_text(chunk["State"])
            district = clean_text(chunk["District"])
            market = clean_text(chunk["Market"])
            commodity = clean_text(chunk["Commodity"])

            # Uttar Pradesh + target commodities
            base = (
                state.str.contains("uttar pradesh", regex=False)
                & commodity.isin(COMMODITIES)
            )

            # Sambhal district or market
            sambhal_related = (
                district.str.contains("sambhal", regex=False)
                | market.str.contains("sambhal", regex=False)
            )

            selected = chunk.loc[
                base & sambhal_related,
                REQUIRED_COLUMNS,
            ].copy()

            if selected.empty:
                continue

            # Convert data types
            selected["Arrival_Date"] = pd.to_datetime(
                selected["Arrival_Date"],
                errors="coerce",
                dayfirst=True,
            )

            selected["Modal_Price"] = pd.to_numeric(
                selected["Modal_Price"],
                errors="coerce",
            )

            # Remove invalid records
            selected = selected.loc[
                selected["Arrival_Date"].notna()
                & selected["Modal_Price"].gt(0)
            ]

            if selected.empty:
                continue

            year_rows += len(selected)

            # Market-level diagnostics
            grouped = (
                selected.groupby(
                    ["State", "District", "Market", "Commodity"],
                    dropna=False,
                )
                .agg(
                    rows=("Modal_Price", "size"),
                    unique_dates=("Arrival_Date", "nunique"),
                    first_date=("Arrival_Date", "min"),
                    last_date=("Arrival_Date", "max"),
                )
                .reset_index()
            )

            grouped["file_year"] = year
            market_results.append(grouped)

            # District-level diagnostics
            district_counts = (
                selected.groupby(
                    ["District", "Commodity"],
                    dropna=False,
                )
                .size()
                .reset_index(name="rows")
            )

            district_counts["file_year"] = year
            district_results.append(district_counts)

        yearly_results.append({
            "file_year": year,
            "sambhal_related_rows": year_rows,
        })

        print(f"  Sambhal-related rows: {year_rows:,}")

    # Save market diagnostics
    if market_results:

        market_report = pd.concat(
            market_results,
            ignore_index=True,
        )

        market_report.to_csv(
            OUTPUT_DIR / "sambhal_market_name_diagnostics.csv",
            index=False,
        )

        print("\nDISTRICT / MARKET / COMMODITY NAMES")

        print(
            market_report.sort_values(
                ["file_year", "District", "Market", "Commodity"]
            ).to_string(index=False)
        )

    else:
        print("\nNo Sambhal-related UP rows found.")

    # Save district diagnostics
    if district_results:

        district_report = pd.concat(
            district_results,
            ignore_index=True,
        )

        district_report.to_csv(
            OUTPUT_DIR / "sambhal_district_diagnostics.csv",
            index=False,
        )

    # Save yearly diagnostics
    yearly_report = pd.DataFrame(yearly_results)

    yearly_report.to_csv(
        OUTPUT_DIR / "sambhal_yearly_diagnostics.csv",
        index=False,
    )

    print("\nYEARLY TOTALS")
    print(yearly_report.to_string(index=False))

    print("\nDiagnostic files saved in:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
