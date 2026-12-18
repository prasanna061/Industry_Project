
import argparse
from pathlib import Path

import pandas as pd


CANDIDATE_MARKETS = [
    "Sultanpur",
    "Pilibhit",
    "Pillibhit",
    "Puwaha",
    "Sambhal",
]

CANDIDATE_COMMODITIES = [
    "Onion",
    "Potato",
    "Tomato",
]


def main(input_file: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    market_parts = []
    commodity_parts = []

    total_rows = 0

    for chunk in pd.read_csv(
        input_file,
        chunksize=150_000,
        dtype=str,
        keep_default_na=False,
    ):
        total_rows += len(chunk)

        for column in [
            "State",
            "District",
            "Market",
            "Commodity",
            "Variety",
            "Grade",
        ]:
            chunk[column] = (
                chunk[column].astype(str).str.strip()
            )

        market_mask = chunk["Market"].str.contains(
            "|".join(CANDIDATE_MARKETS),
            case=False,
            na=False,
            regex=True,
        )

        commodity_mask = chunk["Commodity"].str.contains(
            "|".join(CANDIDATE_COMMODITIES),
            case=False,
            na=False,
            regex=True,
        )

        selected = chunk.loc[
            market_mask & commodity_mask
        ].copy()

        if not selected.empty:
            market_parts.append(selected)

        # Also inspect candidate commodities across UP,
        # in case market names changed in the 2026 file.
        up_mask = chunk["State"].str.contains(
            "Uttar Pradesh",
            case=False,
            na=False,
        )

        up_commodities = chunk.loc[
            up_mask & commodity_mask,
            [
                "State",
                "District",
                "Market",
                "Commodity",
                "Variety",
                "Grade",
                "Arrival_Date",
                "Modal_Price",
            ],
        ].copy()

        if not up_commodities.empty:
            commodity_parts.append(up_commodities)

    print(f"Total rows scanned: {total_rows:,}")

    if market_parts:
        market_df = pd.concat(
            market_parts,
            ignore_index=True,
        )

        market_df.to_csv(
            output_dir / "2026_candidate_market_matches.csv",
            index=False,
        )

        print("\nCandidate market matches:")
        print(
            market_df.groupby(
                ["State", "District", "Market", "Commodity"]
            ).size().to_string()
        )
    else:
        print("\nNo candidate market-name matches found.")

    if commodity_parts:
        commodity_df = pd.concat(
            commodity_parts,
            ignore_index=True,
        )

        commodity_df.to_csv(
            output_dir / "2026_up_commodity_matches.csv",
            index=False,
        )

        print("\nMatching UP markets and commodities:")
        print(
            commodity_df.groupby(
                ["District", "Market", "Commodity"]
            ).size().sort_values(
                ascending=False
            ).head(60).to_string()
        )
    else:
        print("\nNo matching Uttar Pradesh commodities found.")

    print("\nReports saved to:", output_dir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("backend/experiments/output"),
    )

    args = parser.parse_args()

    main(args.input, args.output_dir)
