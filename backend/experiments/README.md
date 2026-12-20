
# Backend Experiments

This directory contains research and diagnostic scripts used to inspect datasets, evaluate data coverage, prepare research datasets, and study time-series properties.

These scripts are separate from the production API application.

## Scripts

| File | Purpose |
|---|---|
| `analyze_research_data.py` | Performs analysis of research datasets. |
| `audit_research_dataset.py` | Audits dataset quality and structure. |
| `diagnose_sambhal_coverage.py` | Examines Sambhal data coverage. |
| `inspect_2026_candidates.py` | Inspects candidate records associated with 2026 data. |
| `inspect_candidate_markets.py` | Inspects candidate markets for research. |
| `inspect_dataset.py` | General dataset inspection. |
| `prepare_research_datasets.py` | Prepares datasets for research workflows. |
| `prepare_sambhal_dataset.py` | Prepares the Sambhal dataset. |
| `stationarity_analysis.py` | Performs time-series stationarity analysis. |

## Output Directories

- `inspection_results/` — outputs from inspection workflows.
- `output/` — generated experiment outputs.
- `research_audit/` — research dataset audit results.

## Running a Script

Run scripts from the backend directory so relative paths resolve as expected.

Example:

```powershell
python experiments/inspect_dataset.py
```

Check the script's command-line arguments and input paths before running it.

## Notes

- These scripts are intended for research, validation, and diagnostics.
- They do not normally participate in live API requests.
- Keep generated results separate from the source datasets.
- Review data coverage and quality before using research outputs for model training.
