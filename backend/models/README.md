
# Backend Model Artifacts

This directory stores forecasting model artifacts, saved configurations, forecast outputs, and experiment-specific model results.

## Structure

```text
models/
├── forecast_7_days.csv
├── mandi_xgboost.json
├── model_config.json
│
├── svr/
├── svr_feature_selection/
├── svr_kernel_comparison/
├── svr_percentage/
├── svr_residual/
├── svr_target_optimization/
├── svr_weighted/
│
└── updated/
```

## Important Root-Level Files

| File | Purpose |
|---|---|
| `forecast_7_days.csv` | Saved forecast output. |
| `mandi_xgboost.json` | XGBoost-related model artifact. |
| `model_config.json` | Model configuration information. |

## Experiment Model Directories

| Directory | Purpose |
|---|---|
| `svr/` | SVR model artifacts. |
| `svr_feature_selection/` | Feature-selection model experiments. |
| `svr_kernel_comparison/` | SVR kernel comparison artifacts. |
| `svr_percentage/` | Percentage-based SVR artifacts. |
| `svr_residual/` | Residual-model experiment artifacts. |
| `svr_target_optimization/` | Target-optimization experiments. |
| `svr_weighted/` | Weighted-model experiments. |

These directories preserve model-development work and alternative configurations.

## Current Production Model Artifacts

The current API uses the commodity-specific directories under:

```text
updated/
├── svr_percentage/
├── svr_percentage_potato/
└── svr_percentage_tomato/
```

They represent the production Onion, Potato, and Tomato forecasting artifacts respectively.

See `updated/README.md` for more details.

## Important

Do not assume that every model in this directory is active in the API.

The active inference workflow is defined by `backend/main.py` and its configured artifact paths. Keep experimental artifacts separate from production artifacts.
