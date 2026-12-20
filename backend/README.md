
# Backend — Mandi Price Intelligence

The backend provides historical mandi price data, short-term commodity forecasts, model metadata, and data-integrity information through a FastAPI application.

It also contains scripts for data inspection, dataset preparation, SVR training, model experiments, and evaluation.

## Technology Stack

- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- Support Vector Regression (SVR)

Install dependencies using:

```powershell
pip install -r requirements.txt
```

## Backend Structure

```text
backend/
│
├── main.py
├── requirements.txt
│
├── baseline_model.py
├── train_model.py
├── train_svr.py
├── train_svr_commodity.py
│
├── train_svr_experiment_1.py
├── train_svr_experiment_2.py
├── train_svr_experiment_3.py
├── train_svr_experiment_4.py
├── train_svr_experiment_5.py
│
├── train_svr_feature_selection.py
├── train_svr_kernel_comparison.py
├── train_svr_target_optimization.py
├── train_svr_percentage_new_data.py
├── og_train_svr_percentage.py
│
├── prepare_model_data.py
├── validate_model_data.py
├── inspect_dataset.py
├── check_crops.py
├── check_market_history.py
├── find_best_market.py
├── find_commodity.py
│
├── data/
├── experiments/
└── models/
```

## 1. API Application

### `main.py`

The main FastAPI application and current backend entry point.

Responsibilities:

- Exposes REST API endpoints.
- Loads historical daily commodity data.
- Reads saved forecast CSV files and model configuration artifacts.
- Provides historical prices and forecast responses.
- Exposes model information and data-integrity status.

Start the backend from the `backend` directory:

```powershell
uvicorn main:app --reload
```

### Available Endpoints

| Endpoint | Purpose |
|---|---|
| `/` | API root |
| `/api/health` | Health check |
| `/api/prices` | Historical prices |
| `/api/forecasts` | Forecast data |
| `/api/svr-forecasts` | Forecast alias |
| `/api/model/info` | Model metadata |
| `/api/integrity/status` | Data-integrity information |

Example:

```text
http://127.0.0.1:8000/api/forecasts?commodity=Onion&market=Sambhal&horizon=7
```

## 2. Model Training Scripts

### Main training scripts

| File | Purpose |
|---|---|
| `baseline_model.py` | Baseline forecasting implementation used for comparison. |
| `train_model.py` | General model training workflow. |
| `train_svr.py` | SVR model training workflow. |
| `train_svr_commodity.py` | Commodity-specific SVR training. |
| `og_train_svr_percentage.py` | Earlier percentage-based SVR implementation. |
| `train_svr_percentage_new_data.py` | Percentage-based SVR training using the newer dataset workflow. |

### SVR experiment scripts

| File | Purpose |
|---|---|
| `train_svr_experiment_1.py` | Price-level MAE optimization experiment. |
| `train_svr_experiment_2.py` | Feature-ablation experiment. |
| `train_svr_experiment_3.py` | Controlled model comparison. |
| `train_svr_experiment_4.py` | Feature-engineering experiment. |
| `train_svr_experiment_5.py` | Seasonal-feature experiment. |
| `train_svr_feature_selection.py` | Evaluates feature-selection strategies. |
| `train_svr_kernel_comparison.py` | Compares SVR kernel configurations. |
| `train_svr_target_optimization.py` | Experiments with forecasting target transformations. |

These scripts are retained for model development and comparison. Their presence does not mean that the API uses every experiment.

### Training example

Train a commodity-specific model:

```powershell
python train_svr_commodity.py --commodity Potato
```

Supported commodities:

- Onion
- Potato
- Tomato

Check the individual script's arguments before running other training workflows.

## 3. Data Inspection and Preparation

| File | Purpose |
|---|---|
| `prepare_model_data.py` | Prepares data for model training. |
| `validate_model_data.py` | Checks prepared model data. |
| `inspect_dataset.py` | Inspects dataset structure and contents. |
| `check_crops.py` | Checks available crop/commodity information. |
| `check_market_history.py` | Inspects market history coverage. |
| `find_best_market.py` | Helps identify suitable markets based on available data. |
| `find_commodity.py` | Searches for commodity information in available data. |

## 4. Data Directory

```text
data/
├── research/
└── processed_sambhal/
```

### `data/research/`

Contains research datasets, cleaned daily commodity datasets, coverage information, and analysis outputs.

The current API reads these three files:

- `sambhal_onion_daily.csv`
- `sambhal_potato_daily.csv`
- `sambhal_tomato_daily.csv`

### `data/processed_sambhal/`

Contains intermediate processed datasets and data-quality diagnostics for Sambhal.

This directory is not the current API's configured historical-data input directory.

See `data/README.md` for more information.

## 5. Experiments Directory

`experiments/` contains scripts for dataset auditing, market coverage inspection, stationarity analysis, and research-data preparation.

These scripts support research and model development rather than serving API requests.

See `experiments/README.md`.

## 6. Models Directory

```text
models/
├── svr/
├── svr_feature_selection/
├── svr_kernel_comparison/
├── svr_percentage/
├── svr_residual/
├── svr_target_optimization/
├── svr_weighted/
└── updated/
```

The directory contains saved model artifacts, configurations, forecast outputs, and experiment results.

### Current production artifacts

The current API uses the commodity-specific directories inside:

```text
models/updated/
├── svr_percentage/
├── svr_percentage_potato/
└── svr_percentage_tomato/
```

These correspond to Onion, Potato, and Tomato respectively.

Other directories are retained for research, historical experiments, or alternative model configurations.

## 7. Important Workflow Distinction

The project has two separate workflows:

**Model development workflow**

```text
Historical data
      ↓
Data preparation
      ↓
Model training
      ↓
Experimentation and evaluation
      ↓
Saved model / forecast artifacts
```

**API serving workflow**

```text
Frontend request
      ↓
FastAPI (main.py)
      ↓
Historical CSV + saved forecast artifacts
      ↓
JSON response
      ↓
Frontend dashboard
```

The API currently serves saved forecasts rather than retraining an SVR model for every request.

## 8. Notes for Future Development

- Keep the API's configured data paths consistent with the actual dataset locations.
- Do not overwrite production artifacts with experimental outputs unintentionally.
- Validate newly generated datasets before training.
- Check forecast dates and freshness metadata when evaluating model outputs.
- Keep commodity-specific training and inference artifacts aligned.
