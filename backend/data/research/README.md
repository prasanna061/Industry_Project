
# Research Datasets

This directory contains cleaned and prepared datasets used for historical price analysis, model development, and the current API.

## Important API Input Files

| File | Commodity |
|---|---|
| `sambhal_onion_daily.csv` | Onion |
| `sambhal_potato_daily.csv` | Potato |
| `sambhal_tomato_daily.csv` | Tomato |

These are the historical daily datasets currently read by `backend/main.py`.

## Other Dataset Files

| File | Description |
|---|---|
| `sambhal_all_markets_daily.csv` | Daily data covering the broader Sambhal market dataset. |
| `sambhal_apmc_onion_daily.csv` | Onion data for the APMC-specific scope. |
| `sambhal_apmc_potato_daily.csv` | Potato data for the APMC-specific scope. |
| `sambhal_apmc_tomato_daily.csv` | Tomato data for the APMC-specific scope. |
| `sambhal_source_rows.csv` | Source-row records. |
| `sambhal_cleaned_source_rows.csv` | Cleaned source-row records. |
| `market_names.csv` | Market-name information. |
| `market_commodity_year_coverage.csv` | Market, commodity, and year coverage summary. |
| `variety_coverage.csv` | Variety coverage summary. |
| `data_quality_summary.csv` | Dataset quality summary. |

## Analysis Directories

- `eda/` — exploratory data analysis outputs.
- `stationarity/` — stationarity-analysis outputs.

## Data Scope

The APMC-specific datasets should not automatically be treated as interchangeable with the broader Sambhal datasets.

Before using a different dataset for training or inference, verify:

- Market coverage.
- Commodity coverage.
- Date range.
- Price aggregation.
- Missing-value handling.
- Compatibility with the model's expected features.

## Usage

The current API uses the three `sambhal_<commodity>_daily.csv` files listed above. The remaining files support research, validation, and alternative data-analysis workflows.
