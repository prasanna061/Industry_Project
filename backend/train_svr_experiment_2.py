from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "research"
    / "sambhal_onion_daily.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "models"
    / "updated"
    / "svr_experiment_2_feature_ablation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
FORECAST_DAYS = 7


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

FEATURE_SETS = {
    "full_24": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "mean_3", "mean_7", "mean_14",
        "std_7", "std_14",
        "change_1", "change_3", "change_7",
        "return_1", "return_3",
        "momentum_1", "acceleration_1",
        "direction_balance_7",
        "trend_7", "trend_14",
        "day_of_week", "month",
        "day_of_year_sin", "day_of_year_cos"
    ],

    "no_calendar": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "mean_3", "mean_7", "mean_14",
        "std_7", "std_14",
        "change_1", "change_3", "change_7",
        "return_1", "return_3",
        "momentum_1", "acceleration_1",
        "direction_balance_7",
        "trend_7", "trend_14"
    ],

    "price_history_volatility": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "mean_3", "mean_7", "mean_14",
        "std_7", "std_14"
    ],

    "trend_momentum": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "change_1", "change_3", "change_7",
        "return_1", "return_3",
        "momentum_1", "acceleration_1",
        "direction_balance_7",
        "trend_7", "trend_14"
    ],

    "without_change_momentum": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
        "mean_3", "mean_7", "mean_14",
        "std_7", "std_14",
        "trend_7", "trend_14",
        "day_of_week", "month",
        "day_of_year_sin", "day_of_year_cos"
    ],

    "short_term": [
        "lag_1", "lag_2", "lag_3",
        "mean_3", "mean_7", "std_7",
        "change_1", "change_3",
        "return_1", "return_3",
        "momentum_1", "acceleration_1",
        "direction_balance_7", "trend_7",
        "day_of_week", "month",
        "day_of_year_sin", "day_of_year_cos"
    ]
}


# Six configurations, including the baseline and Experiment 1 settings.
PARAMETER_CONFIGS = [
    {"C": 1, "epsilon": 0.2, "gamma": 0.005},
    {"C": 1, "epsilon": 0.3, "gamma": 0.002},
    {"C": 1, "epsilon": 0.1, "gamma": 0.005},
    {"C": 10, "epsilon": 0.1, "gamma": 0.005},
    {"C": 10, "epsilon": 0.2, "gamma": 0.002},
    {"C": 50, "epsilon": 0.1, "gamma": 0.001},
]


# ============================================================
# MODEL
# ============================================================

def create_model(params):
    """
    RBF SVR with robust feature scaling and robust target scaling.
    The model predicts percentage price change.
    """

    svr_pipeline = Pipeline([
        ("scaler", RobustScaler()),
        (
            "svr",
            SVR(
                kernel="rbf",
                C=params["C"],
                epsilon=params["epsilon"],
                gamma=params["gamma"]
            )
        )
    ])

    return TransformedTargetRegressor(
        regressor=svr_pipeline,
        transformer=RobustScaler()
    )


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "date",
        "modal_price"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["modal_price"] = pd.to_numeric(
        df["modal_price"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "modal_price"]
    )

    df = df[df["modal_price"] > 0]

    # Keep the historical Sambhal Onion series.
    if "market" in df.columns:
        df = df[
            df["market"].astype(str).str.strip().str.lower()
            == "sambhal"
        ]

    if "commodity" in df.columns:
        df = df[
            df["commodity"].astype(str).str.strip().str.lower()
            == "onion"
        ]

    df = df.sort_values("date")

    # The daily research dataset should already be aggregated.
    # If duplicate dates exist, use their median.
    daily = (
        df.groupby("date", as_index=True)["modal_price"]
        .median()
        .sort_index()
    )

    if len(daily) < 100:
        raise ValueError(
            f"Too few observations after filtering: {len(daily)}"
        )

    return daily


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def build_features(prices):
    """
    Creates features for predicting the price on date t.

    All price-derived features use information available
    up to date t-1. This prevents target-date leakage.
    """

    prices = prices.sort_index().astype(float)

    # Calendar-align the series.
    full_index = pd.date_range(
        start=prices.index.min(),
        end=prices.index.max(),
        freq="D"
    )

    aligned = prices.reindex(full_index).ffill()

    # Shift by one day: features for t only use data through t-1.
    history = aligned.shift(1)

    X = pd.DataFrame(index=full_index)

    # Price lags
    X["lag_1"] = history
    X["lag_2"] = history.shift(1)
    X["lag_3"] = history.shift(2)
    X["lag_7"] = history.shift(6)
    X["lag_14"] = history.shift(13)

    # Rolling statistics
    X["mean_3"] = history.rolling(3).mean()
    X["mean_7"] = history.rolling(7).mean()
    X["mean_14"] = history.rolling(14).mean()

    X["std_7"] = history.rolling(7).std()
    X["std_14"] = history.rolling(14).std()

    # Absolute price changes
    X["change_1"] = history.diff(1)
    X["change_3"] = history.diff(3)
    X["change_7"] = history.diff(7)

    # Percentage returns
    X["return_1"] = history.pct_change(1)
    X["return_3"] = history.pct_change(3)

    # Momentum and acceleration
    X["momentum_1"] = (
        X["change_1"] - X["change_1"].shift(1)
    )

    X["acceleration_1"] = (
        X["momentum_1"] - X["momentum_1"].shift(1)
    )

    # Average direction of recent price movement.
    daily_direction = np.sign(history.diff(1))

    X["direction_balance_7"] = (
        daily_direction.rolling(7).mean()
    )

    # Relative trends
    X["trend_7"] = (
        history / history.shift(7)
    ) - 1

    X["trend_14"] = (
        history / history.shift(14)
    ) - 1

    # Calendar features
    X["day_of_week"] = X.index.dayofweek
    X["month"] = X.index.month

    day_of_year = X.index.dayofyear

    X["day_of_year_sin"] = np.sin(
        2 * np.pi * day_of_year / 365.25
    )

    X["day_of_year_cos"] = np.cos(
        2 * np.pi * day_of_year / 365.25
    )

    return X


# ============================================================
# BUILD SUPERVISED DATASET
# ============================================================

def prepare_supervised_data(prices):
    """
    A target sample is retained only when:
    - The target date has an actual observation.
    - The previous calendar date also has an actual observation.

    Missing dates may be forward-filled for historical features,
    but they are not treated as actual target observations.
    """

    full_index = pd.date_range(
        start=prices.index.min(),
        end=prices.index.max(),
        freq="D"
    )

    actual_prices = prices.reindex(full_index)

    X_all = build_features(prices)

    previous_actual = actual_prices.shift(1)

    target_return = (
        actual_prices - previous_actual
    ) / previous_actual

    valid = (
        actual_prices.notna()
        & previous_actual.notna()
        & target_return.notna()
        & (previous_actual > 0)
    )

    X = X_all.loc[valid].copy()

    y = target_return.loc[valid].copy()

    previous_prices = previous_actual.loc[valid].copy()

    actual_target_prices = actual_prices.loc[valid].copy()

    # Remove any remaining incomplete feature rows.
    complete = X.notna().all(axis=1)

    X = X.loc[complete]
    y = y.loc[complete]
    previous_prices = previous_prices.loc[complete]
    actual_target_prices = actual_target_prices.loc[complete]

    return (
        X,
        y,
        previous_prices,
        actual_target_prices
    )


# ============================================================
# PRICE-LEVEL CV SCORING
# ============================================================

def evaluate_cv_candidate(
    X,
    y,
    previous_prices,
    params,
    n_splits=N_SPLITS
):
    """
    CV score is calculated in actual price units (₹/quintal),
    not percentage-change units.
    """

    splitter = TimeSeriesSplit(n_splits=n_splits)

    fold_maes = []

    for train_idx, val_idx in splitter.split(X):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]

        previous_val_prices = (
            previous_prices.iloc[val_idx].to_numpy()
        )

        model = create_model(params)

        model.fit(X_train, y_train)

        predicted_returns = model.predict(X_val)

        predicted_prices = (
            previous_val_prices
            * (1 + predicted_returns)
        )

        actual_prices = (
            previous_val_prices
            * (1 + y.iloc[val_idx].to_numpy())
        )

        fold_mae = mean_absolute_error(
            actual_prices,
            predicted_prices
        )

        fold_maes.append(fold_mae)

    return float(np.mean(fold_maes)), fold_maes


# ============================================================
# RECURSIVE FORECAST
# ============================================================

def generate_forecast(
    model,
    prices,
    feature_columns,
    days=FORECAST_DAYS
):
    """
    Forecasts recursively. Each predicted price becomes
    available as historical input for the next forecast day.
    """

    extended_prices = prices.copy()

    forecast_rows = []

    for _ in range(days):

        next_date = (
            extended_prices.index.max()
            + pd.Timedelta(days=1)
        )

        # Add a placeholder for the target date.
        # build_features shifts prices by one day, so the
        # feature row uses only prices through the prior day.
        temporary = extended_prices.copy()

        temporary.loc[next_date] = np.nan

        X_future = build_features(temporary)

        future_row = X_future.loc[[next_date], feature_columns]

        if future_row.isna().any().any():
            raise ValueError(
                f"Missing forecast features for {next_date.date()}"
            )

        predicted_return = float(
            model.predict(future_row)[0]
        )

        previous_price = float(
            extended_prices.iloc[-1]
        )

        predicted_price = (
            previous_price * (1 + predicted_return)
        )

        predicted_price = max(0.0, predicted_price)

        forecast_rows.append({
            "date": next_date.date().isoformat(),
            "predicted_modal_price": predicted_price,
            "predicted_percentage_change": predicted_return
        })

        # Add prediction for recursive forecasting.
        extended_prices.loc[next_date] = predicted_price

    return pd.DataFrame(forecast_rows)


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 72)
    print("EXPERIMENT 2: SVR FEATURE ABLATION")
    print("=" * 72)

    print(f"Dataset: {DATA_PATH}")
    print(f"Output:  {OUTPUT_DIR}")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    prices = load_data()

    print(f"\nObservations: {len(prices)}")
    print(f"Date range: {prices.index.min().date()} to "
          f"{prices.index.max().date()}")

    gaps = prices.index.to_series().diff().dt.days
    print(f"Calendar gaps greater than one day: "
          f"{int((gaps > 1).sum())}")

    # --------------------------------------------------------
    # Prepare samples
    # --------------------------------------------------------

    X_all, y, previous_prices, actual_prices = (
        prepare_supervised_data(prices)
    )

    print(f"\nUsable samples: {len(X_all)}")

    split_index = int(
        len(X_all) * (1 - TEST_SIZE)
    )

    X_train_all = X_all.iloc[:split_index]
    X_test_all = X_all.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    previous_test = previous_prices.iloc[split_index:]
    actual_test = actual_prices.iloc[split_index:]

    print(f"Training samples: {len(X_train_all)}")
    print(f"Testing samples:  {len(X_test_all)}")
    print(f"Test begins: {X_test_all.index.min().date()}")

    # --------------------------------------------------------
    # Feature ablation + hyperparameter CV
    # --------------------------------------------------------

    all_results = []
    feature_summary = []

    total_combinations = (
        len(FEATURE_SETS)
        * len(PARAMETER_CONFIGS)
    )

    print("\nStarting feature ablation...")
    print(f"Feature sets: {len(FEATURE_SETS)}")
    print(f"Parameter configurations: {len(PARAMETER_CONFIGS)}")
    print(f"CV combinations: {total_combinations}")
    print(f"Total CV fits: {total_combinations * N_SPLITS}")

    combination_number = 0

    for feature_set_name, feature_columns in FEATURE_SETS.items():

        print("\n" + "-" * 72)
        print(f"FEATURE SET: {feature_set_name}")
        print(f"Number of features: {len(feature_columns)}")
        print("-" * 72)

        X_train = X_train_all[feature_columns]

        best_for_feature_set = None

        for params in PARAMETER_CONFIGS:

            combination_number += 1

            print(
                f"\n[{combination_number}/{total_combinations}] "
                f"{feature_set_name} | {params}"
            )

            cv_mae, fold_maes = evaluate_cv_candidate(
                X=X_train,
                y=y_train,
                previous_prices=previous_prices.iloc[:split_index],
                params=params
            )

            result = {
                "feature_set": feature_set_name,
                "feature_count": len(feature_columns),
                "C": params["C"],
                "epsilon": params["epsilon"],
                "gamma": params["gamma"],
                "cv_price_level_mae": cv_mae,
                "fold_maes": json.dumps(fold_maes)
            }

            all_results.append(result)

            print(f"CV price-level MAE: ₹{cv_mae:.2f}")

            if (
                best_for_feature_set is None
                or cv_mae < best_for_feature_set["cv_price_level_mae"]
            ):
                best_for_feature_set = result

        feature_summary.append(best_for_feature_set)

        print(
            f"\nBest for {feature_set_name}: "
            f"₹{best_for_feature_set['cv_price_level_mae']:.2f}"
        )

    # --------------------------------------------------------
    # Save CV results
    # --------------------------------------------------------

    all_results_df = pd.DataFrame(all_results)

    all_results_df = all_results_df.sort_values(
        "cv_price_level_mae"
    )

    all_results_df.to_csv(
        OUTPUT_DIR / "svr_experiment_2_all_cv_results.csv",
        index=False
    )

    feature_summary_df = pd.DataFrame(feature_summary)

    feature_summary_df = feature_summary_df.sort_values(
        "cv_price_level_mae"
    )

    feature_summary_df.to_csv(
        OUTPUT_DIR / "svr_experiment_2_feature_set_comparison.csv",
        index=False
    )

    # --------------------------------------------------------
    # Select best feature set and parameters
    # --------------------------------------------------------

    best_result = all_results_df.iloc[0]

    best_feature_set = best_result["feature_set"]

    best_feature_columns = FEATURE_SETS[best_feature_set]

    best_params = {
        "C": float(best_result["C"]),
        "epsilon": float(best_result["epsilon"]),
        "gamma": float(best_result["gamma"])
    }

    print("\n" + "=" * 72)
    print("SELECTED CONFIGURATION")
    print("=" * 72)

    print(f"Feature set: {best_feature_set}")
    print(f"Feature count: {len(best_feature_columns)}")
    print(f"Parameters: {best_params}")
    print(
        f"Best CV price-level MAE: "
        f"₹{best_result['cv_price_level_mae']:.2f}"
    )

    # --------------------------------------------------------
    # Held-out test evaluation
    # --------------------------------------------------------

    selected_model = create_model(best_params)

    selected_model.fit(
        X_train_all[best_feature_columns],
        y_train
    )

    predicted_returns = selected_model.predict(
        X_test_all[best_feature_columns]
    )

    previous_test_values = previous_test.to_numpy()

    predicted_test_prices = (
        previous_test_values
        * (1 + predicted_returns)
    )

    predicted_test_prices = np.maximum(
        predicted_test_prices,
        0
    )

    actual_test_values = actual_test.to_numpy()

    persistence_predictions = previous_test_values

    svr_mae = mean_absolute_error(
        actual_test_values,
        predicted_test_prices
    )

    svr_rmse = np.sqrt(
        mean_squared_error(
            actual_test_values,
            predicted_test_prices
        )
    )

    svr_mape = np.mean(
        np.abs(
            (actual_test_values - predicted_test_prices)
            / actual_test_values
        )
    ) * 100

    persistence_mae = mean_absolute_error(
        actual_test_values,
        persistence_predictions
    )

    persistence_rmse = np.sqrt(
        mean_squared_error(
            actual_test_values,
            persistence_predictions
        )
    )

    persistence_mape = np.mean(
        np.abs(
            (actual_test_values - persistence_predictions)
            / actual_test_values
        )
    ) * 100

    improvement = (
        (persistence_mae - svr_mae)
        / persistence_mae
    ) * 100

    print("\n" + "=" * 72)
    print("HELD-OUT TEST RESULTS")
    print("=" * 72)

    print(f"SVR MAE:         ₹{svr_mae:.2f}")
    print(f"SVR RMSE:        ₹{svr_rmse:.2f}")
    print(f"SVR MAPE:        {svr_mape:.2f}%")

    print(f"\nPersistence MAE:  ₹{persistence_mae:.2f}")
    print(f"Persistence RMSE: ₹{persistence_rmse:.2f}")
    print(f"Persistence MAPE: {persistence_mape:.2f}%")

    print(f"\nImprovement over persistence: {improvement:.2f}%")

    # --------------------------------------------------------
    # Save test predictions
    # --------------------------------------------------------

    test_predictions_df = pd.DataFrame({
        "date": X_test_all.index,
        "actual_modal_price": actual_test_values,
        "previous_day_price": previous_test_values,
        "predicted_modal_price": predicted_test_prices,
        "predicted_percentage_change": predicted_returns,
        "persistence_prediction": persistence_predictions
    })

    test_predictions_df.to_csv(
        OUTPUT_DIR / "svr_experiment_2_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # Train final model on all available samples
    # --------------------------------------------------------

    final_model = create_model(best_params)

    final_model.fit(
        X_all[best_feature_columns],
        y
    )

    model_path = (
        OUTPUT_DIR / "svr_experiment_2_model.joblib"
    )

    joblib.dump(final_model, model_path)

    # --------------------------------------------------------
    # Generate seven-day forecast
    # --------------------------------------------------------

    forecast_df = generate_forecast(
        model=final_model,
        prices=prices,
        feature_columns=best_feature_columns,
        days=FORECAST_DAYS
    )

    forecast_df.to_csv(
        OUTPUT_DIR / "svr_experiment_2_forecast_7_days.csv",
        index=False
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config = {
        "experiment": "Experiment 2 - SVR Feature Ablation",
        "model": "RBF SVR",
        "target": "Percentage price change",
        "selection_metric": "Chronological CV price-level MAE",
        "test_metric": "Price-level MAE",
        "market": "Sambhal",
        "commodity": "Onion",
        "dataset": str(DATA_PATH),
        "observations": int(len(prices)),
        "usable_samples": int(len(X_all)),
        "training_samples": int(len(X_train_all)),
        "testing_samples": int(len(X_test_all)),
        "training_end_date": str(X_train_all.index.max().date()),
        "test_start_date": str(X_test_all.index.min().date()),
        "latest_observation": str(prices.index.max().date()),
        "feature_set": best_feature_set,
        "features": best_feature_columns,
        "feature_count": len(best_feature_columns),
        "best_parameters": best_params,
        "best_cv_price_level_mae": float(
            best_result["cv_price_level_mae"]
        ),
        "test_results": {
            "svr_mae": float(svr_mae),
            "svr_rmse": float(svr_rmse),
            "svr_mape_percent": float(svr_mape),
            "persistence_mae": float(persistence_mae),
            "persistence_rmse": float(persistence_rmse),
            "persistence_mape_percent": float(persistence_mape),
            "improvement_over_persistence_percent": float(improvement)
        },
        "forecast_days": FORECAST_DAYS
    }

    with open(
        OUTPUT_DIR / "svr_experiment_2_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("SEVEN-DAY FORECAST")
    print("=" * 72)

    print(forecast_df.to_string(index=False))

    print("\n" + "=" * 72)
    print("EXPERIMENT 2 COMPLETED")
    print("=" * 72)

    print(f"\nAll outputs saved in:\n{OUTPUT_DIR}")

    print("\nGenerated files:")
    for file in sorted(OUTPUT_DIR.iterdir()):
        print(f" - {file.name}")


if __name__ == "__main__":
    main()