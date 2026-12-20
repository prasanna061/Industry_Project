
# Backend Data

This directory contains datasets used during research, data preparation, validation, and forecasting.

## Structure

```text
data/
├── research/
└── processed_sambhal/
```

## `research/`

Contains cleaned daily commodity datasets, source-row information, market coverage summaries, and research analysis outputs.

The current API reads:

- `research/sambhal_onion_daily.csv`
- `research/sambhal_potato_daily.csv`
- `research/sambhal_tomato_daily.csv`

These files provide the historical price data used by the API.

Other files include APMC-specific datasets, source-row extracts, market and variety coverage information, and EDA/stationarity outputs.

## `processed_sambhal/`

Contains intermediate processed Sambhal datasets and diagnostics, including:

- Daily commodity datasets.
- Source-row data.
- District and market-name diagnostics.
- Yearly diagnostics.
- Data-quality reports.

This directory is useful for understanding the data preparation process. It is not the current API's configured historical-data location.

## Data Scope Warning

The broader Sambhal datasets and the `sambhal_apmc_*` datasets do not necessarily represent the same market coverage.

Do not combine them without first checking their market scope, dates, and aggregation rules.

## General Guidelines

1. Inspect datasets before training.
2. Validate date and price columns.
3. Check missing values and duplicate observations.
4. Keep source data separate from processed data.
5. Preserve the exact data scope used by production models.
