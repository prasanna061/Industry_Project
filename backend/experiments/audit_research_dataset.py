
from pathlib import Path
import pandas as pd
import csv
import json
import re

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent

DATA_DIRS = [
    PROJECT_DIR / "C:\Users\mayan\Coding\Industry_Project_upload\data",
    BACKEND_DIR / "data",
]

OUTPUT_DIR = BACKEND_DIR / "experiments" / "research_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 200_000

# Expected Agmarknet-style columns, with common alternatives.
COLUMN_ALIASES = {
    "state": ["state"],
    "district": ["district"],
    "market": ["market"],
    "commodity": ["commodity"],
    "variety": ["variety"],
    "grade": ["grade"],
    "date": ["arrival_date", "date", "arrival date"],
    "min_price": ["min_price", "min price"],
    "max_price": ["max_price", "max price"],
    "modal_price": ["modal_price", "modal price"],
}


def normalize_column(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_column(columns, aliases):
    normalized = {normalize_column(c): c for c in columns}

    for alias in aliases:
        key = normalize_column(alias)
        if key in normalized:
            return normalized[key]

    return None


def discover_files():
    files = []

    for directory in DATA_DIRS:
        if not directory.exists():
            continue

        for year in range(2019, 2027):
            candidate = directory / f"{year}.csv"
            if candidate.exists():
                files.append(candidate)

        # Also inspect the combined historical dataset if present.
        combined = directory / "historical_prices.csv"
        if combined.exists():
            files.append(combined)

    # Remove duplicate paths.
    return list(dict.fromkeys(files))


def read_header(path):
    for encoding in ["utf-8", "utf-8-sig", "latin1"]:
        try:
            with open(path, "r", encoding=encoding, newline="") as file:
                return next(csv.reader(file)), encoding
        except (UnicodeDecodeError, StopIteration):
            continue

    raise RuntimeError(f"Could not read CSV header: {path}")


def parse_dates(series):
    values = series.astype("string").str.strip()

    dates = pd.to_datetime(
        values,
        format="%Y/%m/%d",
        errors="coerce"
    )

    return dates, dates, 0


def clean_text(series):
    return (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


def audit_file(path):
    print(f"\nAuditing: {path}")
    print(f"Size: {path.stat().st_size / (1024 ** 2):,.2f} MB")

    header, encoding = read_header(path)

    columns = {
        key: find_column(header, aliases)
        for key, aliases in COLUMN_ALIASES.items()
    }

    print("Detected columns:")
    print(json.dumps(columns, indent=2))

    required = ["state", "district", "market", "commodity", "date", "modal_price"]
    missing = [key for key in required if columns[key] is None]

    if missing:
        print(f"SKIPPED: missing required columns: {missing}")
        return [], []

    usecols = list(dict.fromkeys(
        column for column in columns.values() if column is not None
    ))

    market_counts = {}
    commodity_counts = {}
    variety_counts = {}
    date_stats = []
    sample_rows = []
    total_rows = 0
    invalid_dates = 0
    ambiguous_dates = 0
    invalid_prices = 0

    reader = pd.read_csv(
        path,
        usecols=usecols,
        chunksize=CHUNK_SIZE,
        encoding=encoding,
        low_memory=False,
        on_bad_lines="skip",
    )

    for chunk in reader:
        total_rows += len(chunk)

        # Rename detected columns to consistent names.
        rename_map = {
            original: standard
            for standard, original in columns.items()
            if original is not None
        }
        chunk = chunk.rename(columns=rename_map)

        for field in ["state", "district", "market", "commodity", "variety", "grade"]:
            if field in chunk.columns:
                chunk[field] = clean_text(chunk[field])

        dates_dayfirst, dates_monthfirst, ambiguous = parse_dates(chunk["date"])
        ambiguous_dates += ambiguous

        # Keep both interpretations in the audit, but do not choose one yet.
        invalid_dates += int(dates_dayfirst.isna().sum())

        if "modal_price" in chunk.columns:
            prices = pd.to_numeric(
                chunk["modal_price"].astype("string").str.replace(",", "", regex=False),
                errors="coerce",
            )
            invalid_prices += int(prices.isna().sum())
            chunk["modal_price_numeric"] = prices

        # Sambhal district only: retain all market names for comparison.
        district_mask = (
            chunk["district"].astype("string").str.strip().str.casefold()
            == "sambhal"
        )
        sambhal = chunk.loc[district_mask].copy()

        if not sambhal.empty:
            sambhal["date_dayfirst"] = dates_dayfirst.loc[sambhal.index]
            sambhal["date_monthfirst"] = dates_monthfirst.loc[sambhal.index]

            # Market x commodity x year counts under both date interpretations.
            for date_mode in ["date_dayfirst", "date_monthfirst"]:
                valid = sambhal.dropna(subset=[date_mode]).copy()
                valid["year"] = valid[date_mode].dt.year

                grouped = (
                    valid.groupby(["market", "commodity", "year"], dropna=False)
                    .size()
                )

                for key, count in grouped.items():
                    market, commodity, year = key
                    output_key = (str(market), str(commodity), int(year), date_mode)
                    market_counts[output_key] = (
                        market_counts.get(output_key, 0) + int(count)
                    )

            # Variety coverage for Sambhal district.
            if "variety" in sambhal.columns:
                grouped = (
                    sambhal.groupby(["market", "commodity", "variety"], dropna=False)
                    .size()
                )

                for key, count in grouped.items():
                    market, commodity, variety = key
                    output_key = (str(market), str(commodity), str(variety))
                    variety_counts[output_key] = (
                        variety_counts.get(output_key, 0) + int(count)
                    )

            # Keep a small sample for manual inspection.
            if len(sample_rows) < 100:
                sample_rows.extend(
                    sambhal.head(100 - len(sample_rows)).to_dict("records")
                )

    file_summary = {
        "file": str(path),
        "rows": total_rows,
        "invalid_dates_dayfirst": invalid_dates,
        "ambiguous_dates": ambiguous_dates,
        "invalid_modal_prices": invalid_prices,
        "encoding": encoding,
    }

    print("File summary:")
    print(json.dumps(file_summary, indent=2))

    return [
        (file_summary, market_counts, variety_counts, sample_rows)
    ], []


def main():
    files = discover_files()

    if not files:
        print("No source CSV files found.")
        print("Expected data/2019.csv through data/2026.csv,")
        print("or backend/data/historical_prices.csv.")
        return

    all_summaries = []
    all_market_counts = {}
    all_variety_counts = {}
    all_samples = []

    for path in files:
        results, _ = audit_file(path)

        for summary, market_counts, variety_counts, samples in results:
            all_summaries.append(summary)

            for key, value in market_counts.items():
                all_market_counts[key] = all_market_counts.get(key, 0) + value

            for key, value in variety_counts.items():
                all_variety_counts[key] = all_variety_counts.get(key, 0) + value

            all_samples.extend(samples)

    pd.DataFrame(all_summaries).to_csv(
        OUTPUT_DIR / "file_summary.csv", index=False
    )

    market_rows = [
        {
            "market": key[0],
            "commodity": key[1],
            "year": key[2],
            "date_interpretation": key[3],
            "row_count": value,
        }
        for key, value in all_market_counts.items()
    ]

    pd.DataFrame(market_rows).sort_values(
        ["market", "commodity", "year", "date_interpretation"]
    ).to_csv(OUTPUT_DIR / "market_commodity_year_counts.csv", index=False)

    variety_rows = [
        {
            "market": key[0],
            "commodity": key[1],
            "variety": key[2],
            "row_count": value,
        }
        for key, value in all_variety_counts.items()
    ]

    pd.DataFrame(variety_rows).sort_values(
        ["market", "commodity", "variety"]
    ).to_csv(OUTPUT_DIR / "variety_counts.csv", index=False)

    if all_samples:
        pd.DataFrame(all_samples).to_csv(
            OUTPUT_DIR / "sambhal_sample_rows.csv", index=False
        )

    print("\nAUDIT COMPLETE")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Generated:")
    print("- file_summary.csv")
    print("- market_commodity_year_counts.csv")
    print("- variety_counts.csv")
    print("- sambhal_sample_rows.csv")


if __name__ == "__main__":
    main()
