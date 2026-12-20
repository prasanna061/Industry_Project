
# Updated Forecasting Models

This directory contains the newer SVR model experiments and the commodity-specific production forecasting artifacts.

## Structure

```text
updated/
├── svr_experiment_1_price_mae/
├── svr_experiment_2_feature_ablation/
├── svr_experiment_3_controlled/
├── svr_experiment_4_feature_engineering/
├── svr_experiment_5_seasonal/
│
├── svr_percentage/
├── svr_percentage_potato/
└── svr_percentage_tomato/
```

## Production Commodity Models

| Directory | Commodity |
|---|---|
| `svr_percentage/` | Onion |
| `svr_percentage_potato/` | Potato |
| `svr_percentage_tomato/` | Tomato |

These directories contain the saved artifacts used by the current API for commodity forecasting.

The forecasting approach uses percentage-change RBF SVR models. The saved forecast outputs and metadata are consumed by the API rather than retraining the estimator on each request.

## Research Experiments

| Directory | Experiment |
|---|---|
| `svr_experiment_1_price_mae/` | Price-level MAE optimization. |
| `svr_experiment_2_feature_ablation/` | Feature-ablation comparison. |
| `svr_experiment_3_controlled/` | Controlled experiment. |
| `svr_experiment_4_feature_engineering/` | Feature-engineering experiment. |
| `svr_experiment_5_seasonal/` | Seasonal-feature experiment. |

These directories are retained for research and comparison. They are not automatically selected by the production API.

## Updating Production Forecasts

When regenerating a commodity forecast:

1. Confirm the correct historical dataset is being used.
2. Run the appropriate commodity-specific training workflow.
3. Inspect the training and evaluation output.
4. Confirm that the expected production artifact directory was updated.
5. Check the forecast dates and generated output.
6. Verify the API response for that commodity.

Example:

```powershell
python train_svr_commodity.py --commodity Potato
```

Run this command from the `backend` directory.

## Important

Do not replace production model artifacts with experimental outputs without verifying that their expected inputs, configuration, and output formats match what `backend/main.py` reads.
