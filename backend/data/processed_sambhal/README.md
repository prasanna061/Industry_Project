
# Processed Sambhal Data

This directory contains processed Sambhal datasets and diagnostic outputs used during data preparation and validation.

## Files

| File | Purpose |
|---|---|
| `sambhal_onion_daily.csv` | Processed daily Onion observations. |
| `sambhal_potato_daily.csv` | Processed daily Potato observations. |
| `sambhal_tomato_daily.csv` | Processed daily Tomato observations. |
| `sambhal_source_rows.csv` | Source-row records associated with processed data. |
| `sambhal_data_quality_report.csv` | Data-quality summary. |
| `sambhal_district_diagnostics.csv` | District-level diagnostic information. |
| `sambhal_market_name_diagnostics.csv` | Market-name inspection and diagnostics. |
| `sambhal_yearly_diagnostics.csv` | Year-wise data diagnostics. |

## Purpose

These files help inspect the results of data cleaning and processing, identify inconsistencies, and understand the available historical coverage.

## API Usage

The current FastAPI application reads its historical daily datasets from `backend/data/research/`, not this directory.

Do not replace the API input files with these datasets without checking their schema, market scope, and compatibility with the production forecasting workflow.
