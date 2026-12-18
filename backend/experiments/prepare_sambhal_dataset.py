
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


COMMODITIES = ["Onion", "Potato", "Tomato"]

REQUIRED_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Grade",
    "Arrival_Date",
    "Min_Price",
    "Max_Price",
    "Modal_Price",
]


def normalize_text(value: object) -> str:
    """Normalize text for reliable filtering."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def normalize_grade(value: object) -> str:
    """Treat FAQ and F.A.Q. as the same grade."""
    text = normalize_text(value)
    text = text.replace(".", "").replace(" ", "")
    return text.upper()


def load_sambhal_rows(
    csv_path: Path,
    chunksize: int,
) -> pd.DataFrame:
    """Read one yearly CSV in chunks and retain Sambhal APMC records."""

    selected_chunks = []

    print(f"\nScanning: {csv_path.name}")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            csv_path,
            chunksize=chunksize,
            low_memory=False,
        ),
        start=1,
    ):
        chunk.columns = chunk.columns.str.strip()

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in chunk.columns
        ]

        if missing:
            raise ValueError(
                f"{csv_path.name} is missing columns: {missing}"
            )

        # Filter the target market and commodities.
        state = chunk["State"].map(normalize_text)
        district = chunk["District"].map(normalize_text)
        market = chunk["Market"].map(normalize_text)
        commodity = chunk["Commodity"].map(normalize_text)

        mask = (
            state.eq("uttar pradesh")
            & district.eq("sambhal")
            & market.eq("sambhal apmc")
            & commodity.isin(
                [name.casefold() for name in COMMODITIES]
            )
        )

        selected = chunk.loc[mask, REQUIRED_COLUMNS].copy()

        if not selected.empty:
            selected_chunks.append(selected)

        if chunk_number % 10 == 0:
            print(
                f"  Processed {chunk_number} chunks | "
                f"matched rows so far: "
                f"{sum(len(x) for x in selected_chunks):,}"
            )

    if not selected_chunks:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    return pd.concat(selected_chunks, ignore_index=True)


def prepare_daily_series(
    raw: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Clean FAQ observations and aggregate them to one row per day."""

    if raw.empty:
        raise ValueError(
            "No Sambhal APMC records were found. "
            "Check the input files and market names."
        )

    data = raw.copy()

    # Parse dates and numeric prices.
    data["Arrival_Date"] = pd.to_datetime(
        data["Arrival_Date"],
        errors="coerce",
    )

    for column in ["Min_Price", "Max_Price", "Modal_Price"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    data["Grade_Normalized"] = data["Grade"].map(normalize_grade)

    # Keep valid FAQ observations with positive modal prices.
    valid_mask = (
        data["Arrival_Date"].notna()
        & data["Modal_Price"].notna()
        & data["Modal_Price"].gt(0)
        & data["Grade_Normalized"].eq("FAQ")
    )

    faq_data = data.loc[valid_mask].copy()

    if faq_data.empty:
        raise ValueError(
            "No valid FAQ records found for Sambhal APMC."
        )

    faq_data["Commodity"] = (
        faq_data["Commodity"].astype(str).str.strip().str.title()
    )

    faq_data["Variety"] = (
        faq_data["Variety"].fillna("Unknown").astype(str).str.strip()
    )

    faq_data["Grade"] = (
        faq_data["Grade"].fillna("Unknown").astype(str).str.strip()
    )

    faq_data["Arrival_Date"] = faq_data[
        "Arrival_Date"
    ].dt.normalize()

    daily_series = {}
    quality_rows = []

    for commodity_name in COMMODITIES:
        commodity_data = faq_data.loc[
            faq_data["Commodity"].str.casefold()
            == commodity_name.casefold()
        ].copy()

        if commodity_data.empty:
            print(f"WARNING: No FAQ data found for {commodity_name}.")
            continue

        # One daily price: median of eligible FAQ modal prices.
        daily = (
            commodity_data.groupby("Arrival_Date")
            .agg(
                modal_price=("Modal_Price", "median"),
                contributing_rows=("Modal_Price", "size"),
                min_price_median=("Min_Price", "median"),
                max_price_median=("Max_Price", "median"),
                varieties=(
                    "Variety",
                    lambda values: " | ".join(
                        sorted(set(values.dropna().astype(str)))
                    ),
                ),
                grades=(
                    "Grade",
                    lambda values: " | ".join(
                        sorted(set(values.dropna().astype(str)))
                    ),
                ),
            )
            .reset_index()
            .sort_values("Arrival_Date")
        )

        daily = daily.rename(
            columns={"Arrival_Date": "date"}
        )

        daily["modal_price"] = daily["modal_price"].round(2)
        daily["min_price_median"] = (
            daily["min_price_median"].round(2)
        )
        daily["max_price_median"] = (
            daily["max_price_median"].round(2)
        )

        daily["days_since_previous_observation"] = (
            daily["date"].diff().dt.days
        )

        daily_series[commodity_name] = daily

        # Quality summary for this commodity.
        quality_rows.append(
            {
                "state": "Uttar Pradesh",
                "district": "Sambhal",
                "market": "Sambhal APMC",
                "commodity": commodity_name,
                "raw_market_rows": int(
                    raw["Commodity"].map(normalize_text)
                    .eq(commodity_name.casefold()).sum()
                ),
                "valid_faq_rows": len(commodity_data),
                "daily_observations": len(daily),
                "first_date": daily["date"].min().date(),
                "last_date": daily["date"].max().date(),
                "unique_varieties": " | ".join(
                    sorted(
                        commodity_data["Variety"]
                        .dropna()
                        .astype(str)
                        .unique()
                    )
                ),
                "unique_grades": " | ".join(
                    sorted(
                        commodity_data["Grade"]
                        .dropna()
                        .astype(str)
                        .unique()
                    )
                ),
                "median_rows_per_day": float(
                    daily["contributing_rows"].median()
                ),
                "maximum_rows_per_day": int(
                    daily["contributing_rows"].max()
                ),
                "median_gap_days": float(
                    daily["days_since_previous_observation"]
                    .dropna()
                    .median()
                )
                if daily["days_since_previous_observation"]
                .notna()
                .any()
                else None,
            }
        )

        print(
            f"{commodity_name}: "
            f"{len(commodity_data):,} FAQ rows -> "
            f"{len(daily):,} daily observations "
            f"({daily['date'].min().date()} to "
            f"{daily['date'].max().date()})"
        )

    quality_report = pd.DataFrame(quality_rows)

    return daily_series, quality_report


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare daily Sambhal APMC Onion, Potato and Tomato "
            "datasets from yearly commodity CSV files."
        )
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("backend/data"),
        help="Directory containing 2019.csv through 2026.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("backend/data/processed_sambhal"),
        help="Directory for cleaned output files",
    )

    parser.add_argument(
        "--chunksize",
        type=int,
        default=250_000,
        help="Number of rows read per chunk",
    )

    args = parser.parse_args()

    if args.chunksize <= 0:
        raise ValueError("--chunksize must be greater than zero.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    yearly_files = [
        args.input_dir / f"{year}.csv"
        for year in range(2019, 2027)
    ]

    available_files = [
        path for path in yearly_files if path.exists()
    ]

    missing_files = [
        path.name for path in yearly_files if not path.exists()
    ]

    if not available_files:
        raise FileNotFoundError(
            f"No yearly CSV files found in: {args.input_dir}"
        )

    if missing_files:
        print("Missing yearly files (will be skipped):")
        for filename in missing_files:
            print(f"  - {filename}")

    print("=" * 65)
    print("SAMBHAL APMC DATASET PREPARATION")
    print("=" * 65)
    print(f"Input directory : {args.input_dir.resolve()}")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Files found     : {len(available_files)}")

    all_rows = []

    for csv_path in available_files:
        selected = load_sambhal_rows(
            csv_path,
            chunksize=args.chunksize,
        )

        print(f"  Matched rows: {len(selected):,}")

        if not selected.empty:
            all_rows.append(selected)

    if not all_rows:
        raise ValueError(
            "No matching Sambhal APMC records found in the input files."
        )

    raw = pd.concat(all_rows, ignore_index=True)

    print("\nTotal Sambhal market rows:", f"{len(raw):,}")

    # Save the extracted records for auditing.
    raw_output = args.output_dir / "sambhal_source_rows.csv"
    raw.to_csv(raw_output, index=False)

    daily_series, quality_report = prepare_daily_series(raw)

    for commodity_name, daily in daily_series.items():
        output_path = (
            args.output_dir
            / f"sambhal_{commodity_name.lower()}_daily.csv"
        )

        daily.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

    quality_path = (
        args.output_dir / "sambhal_data_quality_report.csv"
    )

    quality_report.to_csv(quality_path, index=False)

    print(f"Saved: {quality_path}")
    print(f"Saved: {raw_output}")

    print("\n" + "=" * 65)
    print("PREPARATION COMPLETE")
    print("=" * 65)
    print(quality_report.to_string(index=False))


if __name__ == "__main__":
    main()
