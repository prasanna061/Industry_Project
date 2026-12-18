
from pathlib import Path
from collections import defaultdict
import argparse
import pandas as pd

REQUIRED_COLUMNS = [
    "State", "District", "Market", "Commodity",
    "Variety", "Grade", "Arrival_Date",
    "Min_Price", "Max_Price", "Modal_Price",
    "Commodity_Code",
]

MARKET_COLUMNS = [
    "State", "District", "Market", "Commodity",
]

CHUNK_SIZE = 250_000


def clean_text(series):
    return (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


def update_date_range(item, first, last):
    if pd.notna(first):
        item["first_date"] = (
            first if item["first_date"] is None
            else min(item["first_date"], first)
        )

    if pd.notna(last):
        item["last_date"] = (
            last if item["last_date"] is None
            else max(item["last_date"], last)
        )


def main(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}"
        )

    commodity_stats = defaultdict(lambda: {
        "rows": 0,
        "valid_prices": 0,
        "missing_prices": 0,
        "first_date": None,
        "last_date": None,
    })

    market_stats = defaultdict(lambda: {
        "rows": 0,
        "valid_prices": 0,
        "missing_prices": 0,
        "first_date": None,
        "last_date": None,
        "min_price": None,
        "max_price": None,
        "zero_or_negative_prices": 0,
    })

    missing_counts = defaultdict(int)
    file_stats = []

    total_rows = 0
    invalid_dates = 0
    invalid_modal = 0
    invalid_min = 0
    invalid_max = 0
    nonpositive_prices = 0

    overall_first = None
    overall_last = None

    for file_path in files:
        print(f"\nProcessing {file_path.name}")

        file_rows = 0
        file_first = None
        file_last = None

        reader = pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        )

        for chunk_number, chunk in enumerate(reader, start=1):
            chunk.columns = chunk.columns.str.strip()

            missing_columns = [
                c for c in REQUIRED_COLUMNS
                if c not in chunk.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"{file_path.name} missing columns: "
                    f"{missing_columns}"
                )

            total_rows += len(chunk)
            file_rows += len(chunk)

            for column in REQUIRED_COLUMNS:
                missing_counts[column] += int(
                    chunk[column].isna().sum()
                )

            for column in [
                "State", "District", "Market",
                "Commodity", "Variety", "Grade",
            ]:
                chunk[column] = clean_text(chunk[column])

            dates = pd.to_datetime(
                chunk["Arrival_Date"],
                errors="coerce",
            )

            modal = pd.to_numeric(
                chunk["Modal_Price"],
                errors="coerce",
            )

            minimum = pd.to_numeric(
                chunk["Min_Price"],
                errors="coerce",
            )

            maximum = pd.to_numeric(
                chunk["Max_Price"],
                errors="coerce",
            )

            invalid_dates += int(dates.isna().sum())
            invalid_modal += int(modal.isna().sum())
            invalid_min += int(minimum.isna().sum())
            invalid_max += int(maximum.isna().sum())

            nonpositive_prices += int(
                (modal.notna() & (modal <= 0)).sum()
            )

            valid_dates = dates.dropna()

            if not valid_dates.empty:
                chunk_first = valid_dates.min()
                chunk_last = valid_dates.max()

                file_first = (
                    chunk_first if file_first is None
                    else min(file_first, chunk_first)
                )

                file_last = (
                    chunk_last if file_last is None
                    else max(file_last, chunk_last)
                )

                overall_first = (
                    chunk_first if overall_first is None
                    else min(overall_first, chunk_first)
                )

                overall_last = (
                    chunk_last if overall_last is None
                    else max(overall_last, chunk_last)
                )

            work = chunk[MARKET_COLUMNS].copy()
            work["date"] = dates
            work["price"] = modal

            work["valid"] = modal.notna().astype(int)
            work["missing"] = modal.isna().astype(int)
            work["nonpositive"] = (
                modal.notna() & (modal <= 0)
            ).astype(int)

            # Commodity statistics.
            cg = work.groupby(
                "Commodity",
                dropna=False,
            ).agg(
                rows=("Commodity", "size"),
                valid=("valid", "sum"),
                missing=("missing", "sum"),
                first=("date", "min"),
                last=("date", "max"),
            )

            for commodity, row in cg.iterrows():
                key = (
                    "<MISSING>" if pd.isna(commodity)
                    else str(commodity)
                )

                item = commodity_stats[key]
                item["rows"] += int(row["rows"])
                item["valid_prices"] += int(row["valid"])
                item["missing_prices"] += int(row["missing"])

                update_date_range(
                    item, row["first"], row["last"]
                )

            # Market + commodity statistics.
            mg = work.groupby(
                MARKET_COLUMNS,
                dropna=False,
            ).agg(
                rows=("Commodity", "size"),
                valid=("valid", "sum"),
                missing=("missing", "sum"),
                first=("date", "min"),
                last=("date", "max"),
                min_price=("price", "min"),
                max_price=("price", "max"),
                nonpositive=("nonpositive", "sum"),
            )

            for key, row in mg.iterrows():
                key = tuple(
                    "<MISSING>" if pd.isna(v) else str(v)
                    for v in key
                )

                item = market_stats[key]

                item["rows"] += int(row["rows"])
                item["valid_prices"] += int(row["valid"])
                item["missing_prices"] += int(row["missing"])
                item["zero_or_negative_prices"] += int(
                    row["nonpositive"]
                )

                update_date_range(
                    item, row["first"], row["last"]
                )

                if pd.notna(row["min_price"]):
                    value = float(row["min_price"])
                    item["min_price"] = (
                        value if item["min_price"] is None
                        else min(item["min_price"], value)
                    )

                if pd.notna(row["max_price"]):
                    value = float(row["max_price"])
                    item["max_price"] = (
                        value if item["max_price"] is None
                        else max(item["max_price"], value)
                    )

            print(
                f"  Chunk {chunk_number}: "
                f"{file_rows:,} rows in this file"
            )

        file_stats.append({
            "file": file_path.name,
            "rows": file_rows,
            "first_date": file_first,
            "last_date": file_last,
        })

    # Commodity report.
    commodity_records = []

    for name, values in commodity_stats.items():
        commodity_records.append({
            "Commodity": name,
            **values,
        })

    commodity_df = pd.DataFrame(commodity_records)
    commodity_df = commodity_df.sort_values(
        "rows", ascending=False
    )

    commodity_df.to_csv(
        output_dir / "commodity_summary.csv",
        index=False,
    )

    # Market + commodity report.
    market_records = []

    for key, values in market_stats.items():
        market_records.append({
            **dict(zip(MARKET_COLUMNS, key)),
            **values,
        })

    market_df = pd.DataFrame(market_records)

    if not market_df.empty:
        market_df = market_df.sort_values(
            "rows", ascending=False
        )

    market_df.to_csv(
        output_dir / "market_commodity_summary.csv",
        index=False,
    )

    # Missing-value report.
    missing_df = pd.DataFrame([
        {
            "column": column,
            "missing_values": count,
            "missing_percentage": (
                count / total_rows * 100
            ),
        }
        for column, count in missing_counts.items()
    ])

    missing_df.to_csv(
        output_dir / "data_quality.csv",
        index=False,
    )

    pd.DataFrame(file_stats).to_csv(
        output_dir / "yearly_file_summary.csv",
        index=False,
    )

    report = [
        "COMBINED DATASET INSPECTION",
        "=" * 50,
        f"Files processed: {len(files)}",
        f"Total rows: {total_rows:,}",
        f"Total commodities: {len(commodity_stats):,}",
        f"Market-commodity combinations: {len(market_stats):,}",
        f"First date: {overall_first}",
        f"Last date: {overall_last}",
        "",
        "DATA QUALITY",
        "-" * 50,
        f"Invalid dates: {invalid_dates:,}",
        f"Invalid modal prices: {invalid_modal:,}",
        f"Invalid minimum prices: {invalid_min:,}",
        f"Invalid maximum prices: {invalid_max:,}",
        f"Zero or negative modal prices: {nonpositive_prices:,}",
        "",
        "Duplicate checks have not yet been run globally.",
        "Verify price units before modelling.",
    ]

    (output_dir / "dataset_overview.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report))
    print(f"\nReports saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing yearly CSV files",
    )

    parser.add_argument(
        "--output",
        default="backend/experiments/inspection_results",
    )

    args = parser.parse_args()

    main(args.input_dir, args.output)
