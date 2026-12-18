
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CHUNK_SIZE = 150_000

CANDIDATES = [
    {
        "state": "Uttar Pradesh",
        "district": "Amethi",
        "market": "Sultanpur",
        "commodity": "Onion",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Amethi",
        "market": "Sultanpur",
        "commodity": "Potato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Amethi",
        "market": "Sultanpur",
        "commodity": "Tomato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Pillibhit",
        "market": "Pilibhit",
        "commodity": "Onion",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Pillibhit",
        "market": "Pilibhit",
        "commodity": "Potato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Pillibhit",
        "market": "Pilibhit",
        "commodity": "Tomato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Shahjahanpur",
        "market": "Puwaha",
        "commodity": "Onion",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Shahjahanpur",
        "market": "Puwaha",
        "commodity": "Potato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Shahjahanpur",
        "market": "Puwaha",
        "commodity": "Tomato",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Sambhal",
        "market": "Sambhal",
        "commodity": "Onion",
    },
    {
        "state": "Uttar Pradesh",
        "district": "Sambhal",
        "market": "Sambhal",
        "commodity": "Potato",
    },
]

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
    "Commodity_Code",
]

OUTPUT_COLUMNS = [
    "State",
    "District",
    "Market",
    "Commodity",
    "Year",
]


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def normalize(value: str) -> str:
    return str(value).strip().casefold()


def candidate_key(row: dict) -> tuple:
    return (
        normalize(row["state"]),
        normalize(row["district"]),
        normalize(row["market"]),
        normalize(row["commodity"]),
    )


def row_hash(row: tuple) -> str:
    """
    Hash the complete candidate record.
    Used to identify exact duplicates across yearly files.
    """
    raw = "\x1f".join(str(value).strip() for value in row)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def write_csv(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------
# MAIN INSPECTION
# ---------------------------------------------------------

def inspect(input_dir: Path, output_dir: Path) -> None:
    files = sorted(input_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in: {input_dir.resolve()}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_lookup = {
        candidate_key(candidate): candidate
        for candidate in CANDIDATES
    }

    # Yearly candidate statistics
    yearly_stats = defaultdict(
        lambda: {
            "rows": 0,
            "valid_dates": 0,
            "unique_dates": set(),
            "min_price": float("inf"),
            "max_price": float("-inf"),
            "modal_price_sum": 0.0,
            "modal_price_count": 0,
        }
    )

    # Variety and grade combinations
    variety_grade_stats = defaultdict(int)

    # Candidate duplicate detection across all files
    seen_hashes = set()
    duplicate_records = []

    # File-level summaries
    file_summaries = []

    total_rows_read = 0
    total_candidate_rows = 0
    total_duplicate_rows = 0

    print(f"\nFound {len(files)} CSV files.")
    print(f"Output directory: {output_dir.resolve()}\n")

    for file_index, file_path in enumerate(files, start=1):
        print(
            f"[{file_index}/{len(files)}] Inspecting "
            f"{file_path.name}..."
        )

        file_rows = 0
        file_candidate_rows = 0
        file_dates = []

        try:
            chunks = pd.read_csv(
                file_path,
                chunksize=CHUNK_SIZE,
                dtype=str,
                keep_default_na=False,
                low_memory=False,
            )

            for chunk_number, chunk in enumerate(chunks, start=1):
                missing_columns = [
                    column
                    for column in REQUIRED_COLUMNS
                    if column not in chunk.columns
                ]

                if missing_columns:
                    raise ValueError(
                        f"{file_path.name} is missing columns: "
                        f"{missing_columns}"
                    )

                total_rows_read += len(chunk)
                file_rows += len(chunk)

                # Normalize matching columns
                for column in [
                    "State",
                    "District",
                    "Market",
                    "Commodity",
                    "Variety",
                    "Grade",
                ]:
                    chunk[column] = clean_text(chunk[column])

                chunk["Arrival_Date"] = pd.to_datetime(
                    chunk["Arrival_Date"],
                    errors="coerce",
                )

                # Restrict analysis to selected combinations
                normalized = pd.DataFrame({
                    "state": chunk["State"].str.casefold(),
                    "district": chunk["District"].str.casefold(),
                    "market": chunk["Market"].str.casefold(),
                    "commodity": chunk["Commodity"].str.casefold(),
                })

                mask = pd.Series(False, index=chunk.index)

                for key in candidate_lookup:
                    match = (
                        (normalized["state"] == key[0])
                        & (normalized["district"] == key[1])
                        & (normalized["market"] == key[2])
                        & (normalized["commodity"] == key[3])
                    )
                    mask |= match

                selected = chunk.loc[mask].copy()

                if selected.empty:
                    continue

                file_candidate_rows += len(selected)
                total_candidate_rows += len(selected)

                selected["Year"] = (
                    selected["Arrival_Date"].dt.year
                )

                # Numeric prices
                for column in [
                    "Min_Price",
                    "Max_Price",
                    "Modal_Price",
                ]:
                    selected[column] = pd.to_numeric(
                        selected[column],
                        errors="coerce",
                    )

                # Process each candidate combination
                for candidate in CANDIDATES:
                    candidate_mask = (
                        (selected["State"].str.casefold()
                         == normalize(candidate["state"]))
                        & (selected["District"].str.casefold()
                           == normalize(candidate["district"]))
                        & (selected["Market"].str.casefold()
                           == normalize(candidate["market"]))
                        & (selected["Commodity"].str.casefold()
                           == normalize(candidate["commodity"]))
                    )

                    subset = selected.loc[candidate_mask]

                    if subset.empty:
                        continue

                    for year, year_group in subset.groupby("Year"):
                        if pd.isna(year):
                            continue

                        key = (
                            candidate["state"],
                            candidate["district"],
                            candidate["market"],
                            candidate["commodity"],
                            int(year),
                        )

                        stats = yearly_stats[key]

                        stats["rows"] += len(year_group)

                        valid_dates = year_group[
                            "Arrival_Date"
                        ].dropna()

                        stats["valid_dates"] += len(valid_dates)

                        stats["unique_dates"].update(
                            valid_dates.dt.strftime("%Y-%m-%d").tolist()
                        )

                        valid_min = year_group[
                            "Min_Price"
                        ].dropna()

                        valid_max = year_group[
                            "Max_Price"
                        ].dropna()

                        valid_modal = year_group[
                            "Modal_Price"
                        ].dropna()

                        if not valid_min.empty:
                            stats["min_price"] = min(
                                stats["min_price"],
                                valid_min.min(),
                            )

                        if not valid_max.empty:
                            stats["max_price"] = max(
                                stats["max_price"],
                                valid_max.max(),
                            )

                        stats["modal_price_sum"] += (
                            valid_modal.sum()
                        )

                        stats["modal_price_count"] += (
                            len(valid_modal)
                        )

                    # Variety / grade combinations
                    for _, row in subset.iterrows():
                        variety = row["Variety"].strip()
                        grade = row["Grade"].strip()

                        vg_key = (
                            candidate["state"],
                            candidate["district"],
                            candidate["market"],
                            candidate["commodity"],
                            variety,
                            grade,
                        )

                        variety_grade_stats[vg_key] += 1

                # Candidate duplicate detection
                duplicate_columns = [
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
                    "Commodity_Code",
                ]

                for row in selected[duplicate_columns].itertuples(
                    index=False,
                    name=None,
                ):
                    # Normalize dates and missing values for hashing
                    normalized_row = tuple(
                        "" if pd.isna(value) else str(value).strip()
                        for value in row
                    )

                    digest = row_hash(normalized_row)

                    if digest in seen_hashes:
                        total_duplicate_rows += 1
                        duplicate_records.append({
                            "source_file": file_path.name,
                            "record_hash": digest,
                            "State": row[0],
                            "District": row[1],
                            "Market": row[2],
                            "Commodity": row[3],
                            "Variety": row[4],
                            "Grade": row[5],
                            "Arrival_Date": row[6],
                            "Modal_Price": row[9],
                        })
                    else:
                        seen_hashes.add(digest)

                if chunk_number % 5 == 0:
                    print(
                        f"    Processed {file_rows:,} rows..."
                    )

            file_summaries.append({
                "file": file_path.name,
                "total_rows": file_rows,
                "candidate_rows": file_candidate_rows,
            })

            print(
                f"    Finished: {file_rows:,} rows, "
                f"{file_candidate_rows:,} candidate rows."
            )

        except Exception as exc:
            raise RuntimeError(
                f"Error processing {file_path.name}: {exc}"
            ) from exc

    # -----------------------------------------------------
    # BUILD YEARLY COVERAGE REPORT
    # -----------------------------------------------------

    yearly_output = []

    for key, stats in sorted(yearly_stats.items()):
        state, district, market, commodity, year = key

        dates = sorted(stats["unique_dates"])

        if len(dates) >= 2:
            date_series = pd.to_datetime(dates)
            gaps = date_series.to_series().diff().dt.days.dropna()

            median_gap = float(gaps.median())
            max_gap = int(gaps.max())
        else:
            median_gap = None
            max_gap = None

        average_modal = None

        if stats["modal_price_count"] > 0:
            average_modal = (
                stats["modal_price_sum"]
                / stats["modal_price_count"]
            )

        yearly_output.append({
            "State": state,
            "District": district,
            "Market": market,
            "Commodity": commodity,
            "Year": year,
            "rows": stats["rows"],
            "unique_observation_dates": len(dates),
            "first_date": dates[0] if dates else "",
            "last_date": dates[-1] if dates else "",
            "median_days_between_observations": median_gap,
            "maximum_days_between_observations": max_gap,
            "min_price": (
                stats["min_price"]
                if stats["min_price"] != float("inf")
                else None
            ),
            "max_price": (
                stats["max_price"]
                if stats["max_price"] != float("-inf")
                else None
            ),
            "average_modal_price": average_modal,
        })

    # -----------------------------------------------------
    # BUILD VARIETY / GRADE REPORT
    # -----------------------------------------------------

    variety_output = []

    for key, count in sorted(variety_grade_stats.items()):
        state, district, market, commodity, variety, grade = key

        variety_output.append({
            "State": state,
            "District": district,
            "Market": market,
            "Commodity": commodity,
            "Variety": variety,
            "Grade": grade,
            "rows": count,
        })

    # -----------------------------------------------------
    # BUILD CANDIDATE SUMMARY
    # -----------------------------------------------------

    yearly_df = pd.DataFrame(yearly_output)

    candidate_output = []

    for candidate in CANDIDATES:
        if yearly_df.empty:
            subset = pd.DataFrame()
        else:
            subset = yearly_df[
                (yearly_df["State"].str.casefold()
                 == normalize(candidate["state"]))
                & (yearly_df["District"].str.casefold()
                   == normalize(candidate["district"]))
                & (yearly_df["Market"].str.casefold()
                   == normalize(candidate["market"]))
                & (yearly_df["Commodity"].str.casefold()
                   == normalize(candidate["commodity"]))
            ]

        years_present = (
            sorted(subset["Year"].dropna().astype(int).unique().tolist())
            if not subset.empty
            else []
        )

        candidate_output.append({
            **candidate,
            "total_rows": (
                int(subset["rows"].sum())
                if not subset.empty
                else 0
            ),
            "years_present": ", ".join(map(str, years_present)),
            "number_of_years": len(years_present),
            "has_2019_to_2025": all(
                year in years_present
                for year in range(2019, 2026)
            ),
            "has_2026_data": 2026 in years_present,
        })

    # -----------------------------------------------------
    # SAVE OUTPUTS
    # -----------------------------------------------------

    write_csv(
        yearly_output,
        output_dir / "candidate_yearly_coverage.csv",
    )

    write_csv(
        variety_output,
        output_dir / "candidate_variety_grade.csv",
    )

    write_csv(
        candidate_output,
        output_dir / "candidate_summary.csv",
    )

    write_csv(
        file_summaries,
        output_dir / "candidate_file_summary.csv",
    )

    write_csv(
        duplicate_records,
        output_dir / "candidate_duplicates.csv",
    )

    # -----------------------------------------------------
    # PRINT SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETE")
    print("=" * 65)

    print(f"Total rows scanned: {total_rows_read:,}")
    print(f"Candidate rows inspected: {total_candidate_rows:,}")
    print(f"Exact duplicate candidate rows: {total_duplicate_rows:,}")

    print("\nCandidate summary:")
    print(
        pd.DataFrame(candidate_output).to_string(index=False)
    )

    print("\nReports saved to:")
    print(output_dir.resolve())

    print("\nGenerated files:")
    print("1. candidate_summary.csv")
    print("2. candidate_yearly_coverage.csv")
    print("3. candidate_variety_grade.csv")
    print("4. candidate_file_summary.csv")
    print("5. candidate_duplicates.csv")


# ---------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inspect candidate mandi-commodity combinations."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing the yearly CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("backend/experiments/output"),
        help="Folder for generated inspection reports.",
    )

    args = parser.parse_args()

    inspect(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
    )
