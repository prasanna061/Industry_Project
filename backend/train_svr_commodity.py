
from pathlib import Path
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.svm import SVR
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "research"
MODEL_BASE_DIR = BASE_DIR / "models" / "updated"

COMMODITIES = {
    "Potato": {
        "dataset": "sambhal_potato_daily.csv",
        "model_dir": "svr_percentage_potato",
    },
    "Tomato": {
        "dataset": "sambhal_tomato_daily.csv",
        "model_dir": "svr_percentage_tomato",
    },
}

TEST_SIZE = 0.20
CV_SPLITS = 5
FORECAST_DAYS = 7

FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "mean_3",
    "mean_7",
    "mean_14",
    "std_7",
    "std_14",
    "change_1",
    "change_3",
    "change_7",
    "return_1",
    "return_3",
    "momentum_1",
    "acceleration_1",
    "direction_balance_7",
    "trend_7",
    "trend_14",
    "day_of_week",
    "month",
    "day_of_year_sin",
    "day_of_year_cos",
]

PARAMETER_GRID = [
    {"C": 0.5, "epsilon": 0.1, "gamma": 0.005},
    {"C": 1, "epsilon": 0.2, "gamma": 0.005},
    {"C": 1, "epsilon": 0.3, "gamma": 0.002},
    {"C": 5, "epsilon": 0.2, "gamma": 0.005},
    {"C": 10, "epsilon": 0.2, "gamma": 0.001},
]


# ============================================================
# MODEL PIPELINE
# ============================================================

def create_model(params):

    svr_pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("svr", SVR(
            kernel="rbf",
            C=params["C"],
            epsilon=params["epsilon"],
            gamma=params["gamma"],
        )),
    ])

    return TransformedTargetRegressor(
        regressor=svr_pipeline,
        transformer=RobustScaler(),
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_features(history, target_date):
    """
    history contains calendar-aligned prices strictly before
    target_date. No future observations are used.
    """

    p = np.asarray(history, dtype=float)

    if len(p) < 31:
        raise ValueError("At least 31 historical days are required.")

    def lag(days):
        return float(p[-days])

    def change(days):
        return float(p[-1] - p[-(days + 1)])

    def price_return(days):
        previous = p[-(days + 1)]

        if previous == 0:
            return 0.0

        return float(p[-1] / previous - 1)

    def rolling_mean(window):
        return float(np.mean(p[-window:]))

    def rolling_std(window):
        return float(np.std(p[-window:], ddof=1))

    def normalized_trend(window):
        values = p[-window:]
        x = np.arange(window)

        slope = np.polyfit(x, values, 1)[0]
        mean_price = np.mean(values)

        if mean_price == 0:
            return 0.0

        return float(slope / mean_price)

    recent_changes = np.diff(p[-8:])
    directions = np.sign(recent_changes)

    direction_balance = (
        float(np.mean(directions))
        if len(directions)
        else 0.0
    )

    momentum_1 = change(1) - change(2)
    acceleration_1 = (
        change(1) - 2 * change(2) + change(3)
    )

    day_of_year = target_date.timetuple().tm_yday

    return {
        "lag_1": lag(1),
        "lag_2": lag(2),
        "lag_3": lag(3),
        "lag_7": lag(7),
        "lag_14": lag(14),

        "mean_3": rolling_mean(3),
        "mean_7": rolling_mean(7),
        "mean_14": rolling_mean(14),

        "std_7": rolling_std(7),
        "std_14": rolling_std(14),

        "change_1": change(1),
        "change_3": change(3),
        "change_7": change(7),

        "return_1": price_return(1),
        "return_3": price_return(3),

        "momentum_1": momentum_1,
        "acceleration_1": acceleration_1,

        "direction_balance_7": direction_balance,

        "trend_7": normalized_trend(7),
        "trend_14": normalized_trend(14),

        "day_of_week": target_date.dayofweek,
        "month": target_date.month,

        "day_of_year_sin": np.sin(
            2 * np.pi * day_of_year / 365.25
        ),

        "day_of_year_cos": np.cos(
            2 * np.pi * day_of_year / 365.25
        ),
    }


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(commodity):

    filename = COMMODITIES[commodity]["dataset"]
    dataset_path = DATA_DIR / filename

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required = {"date", "modal_price"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns: {required}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df["modal_price"] = pd.to_numeric(
        df["modal_price"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["date", "modal_price"]
    )

    df = df[df["modal_price"] > 0]

    df = df.sort_values("date")

    df = df.drop_duplicates(
        "date",
        keep="last",
    )

    if df.empty:
        raise ValueError("No valid observations found.")

    return df.set_index("date")["modal_price"].sort_index()


# ============================================================
# CREATE SUPERVISED DATASET
# ============================================================

def create_dataset(prices):

    calendar = pd.date_range(
        start=prices.index.min(),
        end=prices.index.max(),
        freq="D",
    )

    # Forward-fill only for historical feature construction.
    calendar_prices = prices.reindex(calendar).ffill()

    actual_dates = set(prices.index)

    X_rows = []
    y_values = []
    previous_prices = []
    target_dates = []

    # Preserve the baseline's 31-day warm-up.
    for i in range(31, len(calendar)):

        target_date = calendar[i]
        previous_date = calendar[i - 1]

        # Both target and previous calendar date must
        # have actual source observations.
        if target_date not in actual_dates:
            continue

        if previous_date not in actual_dates:
            continue

        history = calendar_prices.iloc[:i].values

        features = calculate_features(
            history,
            target_date,
        )

        previous_price = float(calendar_prices.iloc[i - 1])
        current_price = float(calendar_prices.iloc[i])

        if previous_price <= 0:
            continue

        percentage_change = (
            current_price - previous_price
        ) / previous_price

        X_rows.append(features)
        y_values.append(percentage_change)
        previous_prices.append(previous_price)
        target_dates.append(target_date)

    X = pd.DataFrame(X_rows, columns=FEATURES)

    y = np.asarray(y_values, dtype=float)
    previous_prices = np.asarray(previous_prices, dtype=float)

    return (
        X,
        y,
        previous_prices,
        pd.DatetimeIndex(target_dates),
        calendar_prices,
    )


# ============================================================
# PRICE-LEVEL METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
    }


# ============================================================
# CV USING RECONSTRUCTED PRICE-LEVEL MAE
# ============================================================

def evaluate_cv(X, y, previous_prices):

    splitter = TimeSeriesSplit(n_splits=CV_SPLITS)

    results = []

    for params in PARAMETER_GRID:

        fold_maes = []

        for train_idx, val_idx in splitter.split(X):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]

            model = create_model(params)

            model.fit(X_train, y_train)

            predicted_returns = model.predict(X_val)

            predicted_prices = (
                previous_prices[val_idx]
                * (1 + predicted_returns)
            )

            actual_prices = (
                previous_prices[val_idx]
                * (1 + y_val)
            )

            fold_mae = np.mean(
                np.abs(actual_prices - predicted_prices)
            )

            fold_maes.append(float(fold_mae))

        results.append({
            "parameters": params,
            "mean_cv_price_mae": float(np.mean(fold_maes)),
            "fold_maes": fold_maes,
        })

    results.sort(
        key=lambda item: item["mean_cv_price_mae"]
    )

    return results


# ============================================================
# RECURSIVE FORECAST
# ============================================================

def generate_forecast(
    model,
    calendar_prices,
    forecast_days=FORECAST_DAYS,
):

    history = list(
        calendar_prices.astype(float).values
    )

    current_date = calendar_prices.index[-1]

    forecast_rows = []

    for _ in range(forecast_days):

        target_date = current_date + pd.Timedelta(days=1)

        features = calculate_features(
            history,
            target_date,
        )

        X_next = pd.DataFrame(
            [features],
            columns=FEATURES,
        )

        predicted_return = float(
            model.predict(X_next)[0]
        )

        # Prevent mathematically invalid negative forecasts.
        predicted_return = max(
            predicted_return,
            -0.99,
        )

        previous_price = history[-1]

        predicted_price = (
            previous_price * (1 + predicted_return)
        )

        forecast_rows.append({
            "date": target_date.date().isoformat(),
            "previous_price": round(previous_price, 2),
            "predicted_percentage_change": round(
                predicted_return,
                6,
            ),
            "predicted_modal_price": round(
                predicted_price,
                2,
            ),
        })

        history.append(predicted_price)
        current_date = target_date

    return pd.DataFrame(forecast_rows)


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def train(commodity):

    print("=" * 70)
    print(f"SVR TRAINING: {commodity.upper()}")
    print("=" * 70)

    prices = load_dataset(commodity)

    print(f"Observations: {len(prices)}")
    print(f"Start date: {prices.index.min().date()}")
    print(f"End date: {prices.index.max().date()}")

    X, y, previous_prices, dates, calendar_prices = (
        create_dataset(prices)
    )

    print(f"Usable samples: {len(X)}")

    if len(X) < 100:
        raise ValueError(
            "Insufficient usable observations for training."
        )

    split_index = int(len(X) * (1 - TEST_SIZE))

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y[:split_index]
    y_test = y[split_index:]

    previous_train = previous_prices[:split_index]
    previous_test = previous_prices[split_index:]

    test_dates = dates[split_index:]

    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Test starts: {test_dates[0].date()}")

    # --------------------------------------------------------
    # CROSS VALIDATION
    # --------------------------------------------------------

    print("\nRunning time-series cross-validation...")

    cv_results = evaluate_cv(
        X_train,
        y_train,
        previous_train,
    )

    best_result = cv_results[0]
    best_params = best_result["parameters"]

    print("\nBEST CONFIGURATION")
    print("-" * 50)
    print("Parameters:", best_params)
    print(
        "CV price-level MAE: Rs",
        round(best_result["mean_cv_price_mae"], 2),
    )

    # --------------------------------------------------------
    # HELD-OUT TEST
    # --------------------------------------------------------

    print("\nEvaluating untouched test data...")

    test_model = create_model(best_params)

    test_model.fit(X_train, y_train)

    predicted_returns = test_model.predict(X_test)

    predicted_prices = (
        previous_test * (1 + predicted_returns)
    )

    actual_prices = (
        previous_test * (1 + y_test)
    )

    persistence_prices = previous_test.copy()

    test_metrics = calculate_metrics(
        actual_prices,
        predicted_prices,
    )

    persistence_metrics = calculate_metrics(
        actual_prices,
        persistence_prices,
    )

    improvement = (
        (
            persistence_metrics["MAE"]
            - test_metrics["MAE"]
        )
        / persistence_metrics["MAE"]
    ) * 100

    print("\nHELD-OUT TEST RESULTS")
    print("-" * 50)

    print("SVR:")
    for key, value in test_metrics.items():
        print(f"{key}: Rs {value:.2f}" if key != "MAPE"
              else f"{key}: {value:.2f}%")

    print("\nPersistence:")
    for key, value in persistence_metrics.items():
        print(f"{key}: Rs {value:.2f}" if key != "MAPE"
              else f"{key}: {value:.2f}%")

    print(
        f"\nMAE improvement vs persistence: {improvement:.2f}%"
    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    output_dir = (
        MODEL_BASE_DIR
        / COMMODITIES[commodity]["model_dir"]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prefix = f"svr_percentage_{commodity.lower()}"

    # --------------------------------------------------------
    # SAVE CV RESULTS
    # --------------------------------------------------------

    cv_rows = []

    for result in cv_results:
        row = {
            **result["parameters"],
            "mean_cv_price_mae": result["mean_cv_price_mae"],
        }

        for i, fold_mae in enumerate(result["fold_maes"], 1):
            row[f"fold_{i}_mae"] = fold_mae

        cv_rows.append(row)

    pd.DataFrame(cv_rows).to_csv(
        output_dir / f"{prefix}_cv_results.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------------------------

    test_predictions = pd.DataFrame({
        "date": test_dates,
        "previous_price": previous_test,
        "actual_price": actual_prices,
        "predicted_percentage_change": predicted_returns,
        "predicted_modal_price": predicted_prices,
        "persistence_price": persistence_prices,
    })

    test_predictions.to_csv(
        output_dir / f"{prefix}_test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # TRAIN FINAL MODEL ON ALL OBSERVATIONS
    # --------------------------------------------------------

    print("\nTraining final model on all observations...")

    final_model = create_model(best_params)

    final_model.fit(X, y)

    joblib.dump(
        final_model,
        output_dir / f"{prefix}_model.joblib",
    )

    # --------------------------------------------------------
    # GENERATE FORECAST
    # --------------------------------------------------------

    print("\nGenerating recursive 7-day forecast...")

    forecast = generate_forecast(
        final_model,
        calendar_prices,
    )

    forecast.to_csv(
        output_dir / f"{prefix}_forecast_7_days.csv",
        index=False,
    )

    print("\n7-DAY FORECAST")
    print("-" * 70)
    print(forecast.to_string(index=False))

    # --------------------------------------------------------
    # SAVE CONFIGURATION
    # --------------------------------------------------------

    config = {
        "model_name": "Percentage-Change RBF SVR",
        "commodity": commodity,
        "market": "Sambhal",
        "dataset": str(
            DATA_DIR / COMMODITIES[commodity]["dataset"]
        ),
        "target": (
            "(current_calendar_day_price - "
            "previous_calendar_day_price) / "
            "previous_calendar_day_price"
        ),
        "training_rule": (
            "Target rows require actual observations on both "
            "the target date and previous calendar date. "
            "Missing dates are forward-filled for historical "
            "features only."
        ),
        "kernel": "rbf",
        "features": FEATURES,
        "test_size": TEST_SIZE,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "usable_samples": len(X),
        "training_date_end": dates[split_index - 1].date().isoformat(),
        "test_date_start": dates[split_index].date().isoformat(),
        "best_parameters": best_params,
        "cv_price_level_mae": best_result["mean_cv_price_mae"],
        "test_metrics": test_metrics,
        "persistence_metrics": persistence_metrics,
        "mae_improvement_vs_persistence_percent": improvement,
        "forecast_days": FORECAST_DAYS,
        "latest_observation_date": prices.index.max().date().isoformat(),
    }

    with (
        output_dir / f"{prefix}_config.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print(f"{commodity.upper()} TRAINING COMPLETE")
    print("=" * 70)

    print("Output directory:", output_dir)
    print("Test MAE:", round(test_metrics["MAE"], 2))
    print("Persistence MAE:", round(persistence_metrics["MAE"], 2))

    if improvement > 0:
        print("SVR outperforms persistence.")
    else:
        print("SVR does NOT outperform persistence.")

    return config


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--commodity",
        required=True,
        choices=["Potato", "Tomato"],
        help="Commodity to train.",
    )

    args = parser.parse_args()

    train(args.commodity)
