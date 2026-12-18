
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "sambhal_onion_prices.csv"

OUTPUT_DIR = BASE_DIR / "models" / "svr_feature_selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
N_SPLITS = 5

PARAM_GRID = {
    "regressor__svr__C": [10, 50, 100, 300],
    "regressor__svr__epsilon": [0.05, 0.1, 0.2],
    "regressor__svr__gamma": ["scale", 0.001, 0.01]
}


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_features(history, history_dates, target_date):

    prices = np.asarray(history, dtype=float)
    dates = pd.to_datetime(history_dates)
    target_date = pd.Timestamp(target_date)

    features = {}

    # Price lags
    for lag in [1, 2, 3, 4, 5, 7, 10, 14, 21, 30]:
        features[f"lag_{lag}"] = prices[-lag]

    # Rolling statistics
    for window in [3, 5, 7, 14, 21, 30]:

        recent = prices[-window:]

        features[f"mean_{window}"] = np.mean(recent)
        features[f"median_{window}"] = np.median(recent)
        features[f"std_{window}"] = np.std(recent)
        features[f"range_{window}"] = (
            np.max(recent) - np.min(recent)
        )

    # Changes and returns
    for period in [1, 2, 3, 5, 7, 14]:

        previous = prices[-period - 1]
        change = prices[-1] - previous

        features[f"change_{period}"] = change

        features[f"return_{period}"] = (
            change / previous if previous != 0 else 0
        )

    # Momentum
    change_1 = prices[-1] - prices[-2]
    change_2 = prices[-2] - prices[-3]
    change_3 = prices[-3] - prices[-4]

    features["momentum_1"] = change_1
    features["momentum_2"] = change_2
    features["momentum_3"] = change_3

    features["acceleration_1"] = change_1 - change_2
    features["acceleration_2"] = change_2 - change_3

    features["momentum_change"] = change_1 - change_3

    # Recent direction
    recent_changes = np.diff(prices[-8:])

    features["positive_days_7"] = int(
        np.sum(recent_changes > 0)
    )

    features["negative_days_7"] = int(
        np.sum(recent_changes < 0)
    )

    features["zero_change_days_7"] = int(
        np.sum(recent_changes == 0)
    )

    features["direction_balance_7"] = (
        features["positive_days_7"] -
        features["negative_days_7"]
    )

    last_direction = np.sign(change_1)
    consecutive_direction = 0

    for change in recent_changes[::-1]:

        if np.sign(change) == last_direction and last_direction != 0:
            consecutive_direction += 1
        else:
            break

    features["consecutive_direction"] = consecutive_direction

    # Trends
    for window in [3, 7, 14, 30]:

        recent = prices[-window:]

        features[f"trend_{window}"] = (
            (recent[-1] - recent[0]) / (window - 1)
        )

    # Price relative to averages
    for window in [7, 14, 30]:

        recent = prices[-window:]

        features[f"price_vs_mean_{window}"] = (
            prices[-1] - np.mean(recent)
        )

        features[f"price_vs_median_{window}"] = (
            prices[-1] - np.median(recent)
        )

    # Volatility
    for window in [7, 14, 30]:

        changes = np.diff(prices[-window:])

        features[f"volatility_{window}"] = np.std(changes)

        features[f"absolute_volatility_{window}"] = (
            np.mean(np.abs(changes))
        )

    # Recent shock indicators
    features["last_absolute_change"] = abs(change_1)

    features["last_percentage_change"] = (
        change_1 / prices[-2]
        if prices[-2] != 0 else 0
    )

    features["largest_recent_change"] = np.max(
        np.abs(recent_changes)
    )

    features["price_range_7"] = (
        np.max(prices[-7:]) - np.min(prices[-7:])
    )

    # Calendar
    features["day_of_week"] = target_date.dayofweek
    features["month"] = target_date.month
    features["day_of_year"] = target_date.dayofyear

    features["day_of_year_sin"] = np.sin(
        2 * np.pi * target_date.dayofyear / 365.25
    )

    features["day_of_year_cos"] = np.cos(
        2 * np.pi * target_date.dayofyear / 365.25
    )

    features["days_since_last_observation"] = (
        target_date - dates[-1]
    ).days

    return features


# ============================================================
# CREATE DATASET
# ============================================================

def create_dataset(df):

    prices = df["modal_price"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["report_date"]).to_numpy()

    rows = []
    targets = []
    target_dates = []
    previous_prices = []

    for i in range(31, len(df)):

        features = calculate_features(
            prices[:i],
            dates[:i],
            pd.Timestamp(dates[i])
        )

        rows.append(features)

        # Predict price change, not absolute price.
        targets.append(prices[i] - prices[i - 1])

        target_dates.append(pd.Timestamp(dates[i]))
        previous_prices.append(prices[i - 1])

    X = pd.DataFrame(rows)

    X = X.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return (
        X,
        np.asarray(targets, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float)
    )


# ============================================================
# FEATURE SETS
# ============================================================

COMPACT_FEATURES = [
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
    "day_of_year_cos"
]


TREND_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "lag_14",
    "lag_30",

    "mean_3",
    "mean_7",
    "mean_14",
    "mean_30",

    "median_7",
    "median_14",

    "change_1",
    "change_3",
    "change_7",
    "change_14",

    "momentum_1",
    "momentum_2",
    "momentum_3",

    "acceleration_1",
    "acceleration_2",

    "trend_3",
    "trend_7",
    "trend_14",
    "trend_30",

    "volatility_7",
    "volatility_14",

    "price_vs_mean_7",
    "price_vs_mean_14",

    "direction_balance_7",
    "positive_days_7",
    "negative_days_7",

    "day_of_week",
    "month",
    "day_of_year_sin",
    "day_of_year_cos"
]


# ============================================================
# MODEL
# ============================================================

def build_model():

    pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("svr", SVR(kernel="rbf"))
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=RobustScaler()
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mape = np.mean(
        np.abs(
            (actual - predicted) /
            np.maximum(np.abs(actual), 1)
        )
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape)
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("FEATURE-OPTIMIZED SVR EXPERIMENT")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

df["report_date"] = pd.to_datetime(
    df["report_date"], errors="coerce"
)

df["modal_price"] = pd.to_numeric(
    df["modal_price"], errors="coerce"
)

for column in ["state_name", "district_name", "commodity"]:
    df[column] = df[column].astype(str).str.strip()

df = df[
    (df["state_name"].str.lower() == "uttar pradesh") &
    (df["district_name"].str.lower() == "sambhal") &
    (df["commodity"].str.lower() == "onion")
].copy()

df = df.dropna(
    subset=["report_date", "modal_price"]
)

df = df[df["modal_price"] > 0]

df = df.sort_values("report_date")

df = df.drop_duplicates(
    subset=["report_date"],
    keep="last"
).reset_index(drop=True)

print(f"\nObservations: {len(df)}")
print(
    f"Date range: {df['report_date'].min().date()} "
    f"to {df['report_date'].max().date()}"
)


# ============================================================
# DATASET AND CHRONOLOGICAL SPLIT
# ============================================================

X, y, target_dates, previous_prices = create_dataset(df)

split_index = int(len(X) * (1 - TEST_SIZE))

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y[:split_index]
y_test = y[split_index:]

test_dates = target_dates[split_index:]
test_previous_prices = previous_prices[split_index:]

actual_test_prices = test_previous_prices + y_test

print(f"\nTotal feature rows: {len(X)}")
print(f"Total features: {X.shape[1]}")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"Test begins: {test_dates[0].date()}")


# ============================================================
# DEFINE EXPERIMENTS
# ============================================================

FEATURE_SETS = {
    "full_83": list(X.columns),
    "compact": COMPACT_FEATURES,
    "trend_focused": TREND_FEATURES
}

results = []
saved_models = {}
saved_predictions = {}


# ============================================================
# RUN EXPERIMENTS
# ============================================================

for experiment_name, feature_names in FEATURE_SETS.items():

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment_name.upper()}")
    print("=" * 65)

    # Validate requested features.
    missing = [
        name for name in feature_names
        if name not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features for {experiment_name}: {missing}"
        )

    X_train_selected = X_train[feature_names]
    X_test_selected = X_test[feature_names]

    print(f"Feature count: {len(feature_names)}")

    search = GridSearchCV(
        estimator=build_model(),
        param_grid=PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=N_SPLITS),
        n_jobs=-1,
        verbose=0
    )

    search.fit(
        X_train_selected,
        y_train
    )

    best_model = search.best_estimator_

    cv_mae = -search.best_score_

    print(f"Best CV MAE: Rs {cv_mae:.2f}")
    print("Best parameters:", search.best_params_)

    predicted_changes = best_model.predict(
        X_test_selected
    )

    predicted_prices = (
        test_previous_prices + predicted_changes
    )

    metrics = calculate_metrics(
        actual_test_prices,
        predicted_prices
    )

    print(f"Test MAE: Rs {metrics['MAE']:.2f}")
    print(f"Test RMSE: Rs {metrics['RMSE']:.2f}")
    print(f"Test MAPE: {metrics['MAPE']:.2f}%")

    results.append({
        "experiment": experiment_name,
        "feature_count": len(feature_names),
        "cv_mae": cv_mae,
        "test_mae": metrics["MAE"],
        "test_rmse": metrics["RMSE"],
        "test_mape": metrics["MAPE"],
        "best_params": search.best_params_
    })

    saved_models[experiment_name] = best_model
    saved_predictions[experiment_name] = predicted_prices


# ============================================================
# BASELINE
# ============================================================

persistence_predictions = test_previous_prices.copy()

persistence_metrics = calculate_metrics(
    actual_test_prices,
    persistence_predictions
)

print("\n" + "=" * 65)
print("PERSISTENCE BASELINE")
print("=" * 65)

print(f"MAE: Rs {persistence_metrics['MAE']:.2f}")
print(f"RMSE: Rs {persistence_metrics['RMSE']:.2f}")
print(f"MAPE: {persistence_metrics['MAPE']:.2f}%")


# ============================================================
# RESULTS COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "cv_mae"
).reset_index(drop=True)

results_df.to_csv(
    OUTPUT_DIR / "feature_selection_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FEATURE SET COMPARISON")
print("=" * 65)

print(
    results_df[
        [
            "experiment",
            "feature_count",
            "cv_mae",
            "test_mae",
            "test_rmse",
            "test_mape"
        ]
    ].to_string(index=False)
)

best_name = results_df.iloc[0]["experiment"]

print(f"\nBest training CV feature set: {best_name}")

best_model = saved_models[best_name]

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_feature_svr_model.joblib"
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

prediction_data = {
    "report_date": test_dates,
    "actual_modal_price": actual_test_prices,
    "previous_actual_price": test_previous_prices,
    "persistence_prediction": persistence_predictions
}

for name, predictions in saved_predictions.items():

    prediction_data[f"{name}_prediction"] = predictions

    prediction_data[f"{name}_absolute_error"] = np.abs(
        actual_test_prices - predictions
    )

prediction_df = pd.DataFrame(prediction_data)

prediction_df.to_csv(
    OUTPUT_DIR / "feature_selection_test_predictions.csv",
    index=False
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "commodity": "Onion",
    "state": "Uttar Pradesh",
    "district": "Sambhal",
    "test_size": TEST_SIZE,
    "training_rows": len(X_train),
    "test_rows": len(X_test),
    "total_features": X.shape[1],
    "feature_sets": {
        name: features
        for name, features in FEATURE_SETS.items()
    },
    "best_feature_set": best_name,
    "persistence_metrics": persistence_metrics,
    "experiments": results
}

with open(
    OUTPUT_DIR / "feature_selection_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4,
        default=str
    )


print("\n" + "=" * 65)
print("FEATURE SELECTION EXPERIMENT COMPLETE")
print("=" * 65)

print(f"\nOutput folder: {OUTPUT_DIR}")

print("- feature_selection_comparison.csv")
print("- feature_selection_test_predictions.csv")
print("- feature_selection_config.json")
print("- best_feature_svr_model.joblib")
