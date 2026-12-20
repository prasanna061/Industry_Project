
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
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
    / "svr_experiment_3_controlled"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
N_SPLITS = 5
FORECAST_DAYS = 7

EXPECTED_SAMPLES = 2379
EXPECTED_TRAIN = 1903
EXPECTED_TEST = 476
EXPECTED_TEST_START = "2024-06-25"


# ============================================================
# FEATURE SETS
# ============================================================

FULL_24 = [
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

SHORT_TERM_18 = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "mean_3",
    "mean_7",
    "mean_14",
    "std_7",
    "change_1",
    "change_3",
    "change_7",
    "return_1",
    "return_3",
    "momentum_1",
    "acceleration_1",
    "direction_balance_7",
    "trend_7",
    "day_of_week"
]

COMPACT_7DAY = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_7",
    "mean_3",
    "mean_7",
    "std_7",
    "change_1",
    "change_3",
    "change_7",
    "return_1",
    "return_3",
    "momentum_1",
    "acceleration_1",
    "direction_balance_7",
    "trend_7"
]

COMPACT_14DAY = [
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
    "change_14",
    "return_1",
    "return_3",
    "momentum_1",
    "acceleration_1",
    "direction_balance_7",
    "trend_7",
    "trend_14"
]

FEATURE_SETS = {
    "full_24": FULL_24,
    "short_term_18": SHORT_TERM_18,
    "compact_7day": COMPACT_7DAY,
    "compact_14day": COMPACT_14DAY
}


# ============================================================
# SVR PARAMETER CONFIGURATIONS
# ============================================================

PARAM_CONFIGS = [
    {
        "C": 1,
        "epsilon": 0.2,
        "gamma": 0.005
    },
    {
        "C": 1,
        "epsilon": 0.3,
        "gamma": 0.002
    },
    {
        "C": 1,
        "epsilon": 0.1,
        "gamma": 0.005
    },
    {
        "C": 10,
        "epsilon": 0.2,
        "gamma": 0.002
    }
]


# ============================================================
# COMPLETE BASELINE FEATURE ENGINEERING
# ============================================================

def calculate_features(history_prices, history_dates, target_date):

    prices = np.asarray(history_prices, dtype=float)
    dates = pd.to_datetime(history_dates)
    target_date = pd.Timestamp(target_date)

    if len(prices) < 31:
        raise ValueError(
            "At least 31 calendar days of history are required."
        )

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

    # Momentum and acceleration
    change_1 = prices[-1] - prices[-2]
    change_2 = prices[-2] - prices[-3]
    change_3 = prices[-3] - prices[-4]

    features["momentum_1"] = change_1
    features["momentum_2"] = change_2
    features["momentum_3"] = change_3

    features["acceleration_1"] = change_1 - change_2
    features["acceleration_2"] = change_2 - change_3

    features["momentum_change"] = change_1 - change_3

    # Recent movement direction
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
        features["positive_days_7"]
        - features["negative_days_7"]
    )

    # Consecutive movement direction
    last_direction = np.sign(change_1)
    consecutive_direction = 0

    for change in recent_changes[::-1]:

        if (
            np.sign(change) == last_direction
            and last_direction != 0
        ):
            consecutive_direction += 1
        else:
            break

    features["consecutive_direction"] = consecutive_direction

    # Trend
    for window in [3, 7, 14, 30]:

        recent = prices[-window:]

        features[f"trend_{window}"] = (
            (recent[-1] - recent[0]) / (window - 1)
        )

    # Price versus rolling averages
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

    features["last_absolute_change"] = abs(change_1)

    features["last_percentage_change"] = (
        change_1 / prices[-2] if prices[-2] != 0 else 0
    )

    features["largest_recent_change"] = np.max(
        np.abs(recent_changes)
    )

    features["price_range_7"] = (
        np.max(prices[-7:]) - np.min(prices[-7:])
    )

    # Calendar features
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
# DATASET CREATION
# EXACT BASELINE CALENDAR AND TARGET RULES
# ============================================================

def create_dataset(df):

    observed = (
        df.set_index("date")["modal_price"]
        .sort_index()
    )

    calendar = pd.date_range(
        start=observed.index.min(),
        end=observed.index.max(),
        freq="D"
    )

    # Forward-fill only for historical feature construction.
    calendar_prices = observed.reindex(calendar).ffill()

    is_observed = pd.Series(
        calendar.isin(observed.index),
        index=calendar
    )

    prices = calendar_prices.to_numpy(dtype=float)
    dates = calendar.to_numpy()

    rows = []
    percentage_changes = []
    target_dates = []
    previous_prices = []

    # IMPORTANT: same 31-day warm-up as original baseline.
    for i in range(31, len(calendar)):

        # Both target day and previous calendar day
        # must have actual market observations.
        if not (
            is_observed.iloc[i]
            and is_observed.iloc[i - 1]
        ):
            continue

        current_price = prices[i]
        previous_price = prices[i - 1]

        if previous_price <= 0:
            continue

        features = calculate_features(
            prices[:i],
            dates[:i],
            pd.Timestamp(dates[i])
        )

        percentage_change = (
            current_price - previous_price
        ) / previous_price

        rows.append(features)
        percentage_changes.append(percentage_change)
        target_dates.append(pd.Timestamp(dates[i]))
        previous_prices.append(previous_price)

    X = pd.DataFrame(rows)

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    if X.empty:
        raise ValueError(
            "No usable consecutive-day samples were created."
        )

    return (
        X,
        np.asarray(percentage_changes, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float),
        calendar_prices
    )


# ============================================================
# MODEL
# ============================================================

def build_model(params):

    pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("svr", SVR(
            kernel="rbf",
            C=params["C"],
            epsilon=params["epsilon"],
            gamma=params["gamma"]
        ))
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
            (actual - predicted)
            / np.maximum(np.abs(actual), 1)
        )
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape)
    }


# ============================================================
# PRICE-LEVEL CROSS-VALIDATION
# ============================================================

def evaluate_cv(
    X,
    y,
    previous_prices,
    features,
    params,
    splitter
):

    fold_scores = []

    for train_indices, validation_indices in splitter.split(X):

        X_train = X.iloc[train_indices][features]
        X_valid = X.iloc[validation_indices][features]

        y_train = y[train_indices]
        y_valid = y[validation_indices]

        valid_previous_prices = (
            previous_prices[validation_indices]
        )

        model = build_model(params)

        model.fit(X_train, y_train)

        predicted_changes = model.predict(X_valid)

        predicted_prices = (
            valid_previous_prices * (1 + predicted_changes)
        )

        actual_prices = (
            valid_previous_prices * (1 + y_valid)
        )

        fold_mae = mean_absolute_error(
            actual_prices,
            predicted_prices
        )

        fold_scores.append(float(fold_mae))

    return fold_scores


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EXPERIMENT 3: CONTROLLED SVR FEATURE COMPARISON")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

required_columns = {
    "market",
    "commodity",
    "date",
    "modal_price"
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

df["market"] = df["market"].astype(str).str.strip()
df["commodity"] = df["commodity"].astype(str).str.strip()

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce"
)

df["modal_price"] = pd.to_numeric(
    df["modal_price"],
    errors="coerce"
)

df = df[
    (df["market"].str.casefold() == "sambhal")
    & (df["commodity"].str.casefold() == "onion")
].copy()

df = df.dropna(
    subset=["date", "modal_price"]
)

df = df[
    df["modal_price"] > 0
]

df = df.sort_values(
    "date"
).reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No valid Sambhal Onion observations found."
    )

if df["date"].duplicated().any():
    raise ValueError(
        "Duplicate dates found in the prepared daily dataset."
    )

print(f"\nDataset: {DATA_PATH}")
print(f"Observations: {len(df)}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")

gap_days = df["date"].diff().dt.days

print(
    "Calendar gaps greater than one day: "
    f"{int((gap_days > 1).sum())}"
)


# ============================================================
# CREATE ALIGNED DATASET
# ============================================================

X, y, target_dates, previous_prices, calendar_prices = (
    create_dataset(df)
)

split_index = int(len(X) * (1 - TEST_SIZE))

test_start = target_dates[split_index].strftime("%Y-%m-%d")

print("\n" + "=" * 70)
print("BASELINE ALIGNMENT VALIDATION")
print("=" * 70)

print(f"Usable samples : {len(X)}")
print(f"Training rows  : {split_index}")
print(f"Test rows      : {len(X) - split_index}")
print(f"Test starts    : {test_start}")

alignment_ok = (
    len(X) == EXPECTED_SAMPLES
    and split_index == EXPECTED_TRAIN
    and len(X) - split_index == EXPECTED_TEST
    and test_start == EXPECTED_TEST_START
)

if not alignment_ok:

    raise RuntimeError(
        "\nDATA ALIGNMENT FAILED. Training stopped.\n"
        f"Expected samples: {EXPECTED_SAMPLES}\n"
        f"Actual samples: {len(X)}\n"
        f"Expected training rows: {EXPECTED_TRAIN}\n"
        f"Actual training rows: {split_index}\n"
        f"Expected test rows: {EXPECTED_TEST}\n"
        f"Actual test rows: {len(X) - split_index}\n"
        f"Expected test start: {EXPECTED_TEST_START}\n"
        f"Actual test start: {test_start}\n"
    )

print("\nSUCCESS: Dataset matches original baseline.")

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y[:split_index]
y_test = y[split_index:]

test_dates = target_dates[split_index:]

test_previous_prices = previous_prices[split_index:]

actual_test_prices = (
    test_previous_prices * (1 + y_test)
)

print("\nFeature sets:")

for name, features in FEATURE_SETS.items():
    print(f"{name}: {len(features)} features")


# ============================================================
# CONTROLLED CROSS-VALIDATION
# 4 FEATURE SETS x 4 PARAMETER CONFIGURATIONS x 5 FOLDS
# ============================================================

print("\n" + "=" * 70)
print("STARTING CONTROLLED TIME-SERIES CROSS-VALIDATION")
print("=" * 70)

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS
)

all_results = []

best_score = float("inf")
best_feature_name = None
best_params = None
best_features = None

total_combinations = (
    len(FEATURE_SETS) * len(PARAM_CONFIGS)
)

combination_number = 0

for feature_name, features in FEATURE_SETS.items():

    missing_features = [
        feature
        for feature in features
        if feature not in X.columns
    ]

    if missing_features:
        raise ValueError(
            f"{feature_name} has missing features: {missing_features}"
        )

    for params in PARAM_CONFIGS:

        combination_number += 1

        print(
            f"\nCombination {combination_number}/{total_combinations}"
        )

        print(f"Feature set: {feature_name}")
        print(f"Features: {len(features)}")
        print(f"Parameters: {params}")

        fold_scores = evaluate_cv(
            X_train,
            y_train,
            previous_prices[:split_index],
            features,
            params,
            splitter
        )

        mean_cv_mae = float(np.mean(fold_scores))

        print(
            f"Fold MAEs: "
            f"{[round(score, 2) for score in fold_scores]}"
        )

        print(
            f"Mean CV price-level MAE: Rs {mean_cv_mae:.2f}"
        )

        result = {
            "feature_set": feature_name,
            "feature_count": len(features),
            "C": params["C"],
            "epsilon": params["epsilon"],
            "gamma": params["gamma"],
            "mean_cv_price_level_mae": mean_cv_mae,
            "fold_maes": json.dumps(fold_scores)
        }

        all_results.append(result)

        if mean_cv_mae < best_score:

            best_score = mean_cv_mae
            best_feature_name = feature_name
            best_params = params.copy()
            best_features = features.copy()


# ============================================================
# SAVE CROSS-VALIDATION RESULTS
# ============================================================

cv_results_df = pd.DataFrame(all_results)

cv_results_df = cv_results_df.sort_values(
    "mean_cv_price_level_mae"
).reset_index(drop=True)

cv_results_df.to_csv(
    OUTPUT_DIR / "svr_experiment_3_all_cv_results.csv",
    index=False
)

feature_comparison = (
    cv_results_df
    .groupby("feature_set")
    .agg(
        feature_count=("feature_count", "first"),
        best_cv_mae=("mean_cv_price_level_mae", "min"),
        average_cv_mae=("mean_cv_price_level_mae", "mean")
    )
    .reset_index()
    .sort_values("best_cv_mae")
)

feature_comparison.to_csv(
    OUTPUT_DIR / "svr_experiment_3_feature_comparison.csv",
    index=False
)


# ============================================================
# SELECT BEST CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("BEST CROSS-VALIDATION CONFIGURATION")
print("=" * 70)

print(f"Feature set: {best_feature_name}")
print(f"Feature count: {len(best_features)}")
print(f"Parameters: {best_params}")
print(f"CV price-level MAE: Rs {best_score:.2f}")


# ============================================================
# HELD-OUT TEST EVALUATION
# ============================================================

print("\nEvaluating selected model on untouched test data...")

best_model = build_model(best_params)

best_model.fit(
    X_train[best_features],
    y_train
)

predicted_test_changes = best_model.predict(
    X_test[best_features]
)

predicted_test_prices = (
    test_previous_prices
    * (1 + predicted_test_changes)
)

svr_metrics = calculate_metrics(
    actual_test_prices,
    predicted_test_prices
)

persistence_predictions = test_previous_prices.copy()

persistence_metrics = calculate_metrics(
    actual_test_prices,
    persistence_predictions
)

improvement = (
    (
        persistence_metrics["MAE"]
        - svr_metrics["MAE"]
    )
    / persistence_metrics["MAE"]
) * 100 if persistence_metrics["MAE"] != 0 else 0


print("\n" + "=" * 70)
print("HELD-OUT TEST RESULTS")
print("=" * 70)

print("\nSelected SVR:")
print(f"MAE:  Rs {svr_metrics['MAE']:.2f}")
print(f"RMSE: Rs {svr_metrics['RMSE']:.2f}")
print(f"MAPE: {svr_metrics['MAPE']:.2f}%")

print("\nPersistence baseline:")
print(f"MAE:  Rs {persistence_metrics['MAE']:.2f}")
print(f"RMSE: Rs {persistence_metrics['RMSE']:.2f}")
print(f"MAPE: {persistence_metrics['MAPE']:.2f}%")

print(
    f"\nMAE improvement vs persistence: {improvement:.2f}%"
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_predictions = pd.DataFrame({

    "date": test_dates,

    "actual_modal_price": actual_test_prices,

    "previous_actual_price": test_previous_prices,

    "actual_percentage_change": y_test,

    "predicted_percentage_change": predicted_test_changes,

    "svr_prediction": predicted_test_prices,

    "persistence_prediction": persistence_predictions,

    "svr_absolute_error": np.abs(
        actual_test_prices - predicted_test_prices
    ),

    "persistence_absolute_error": np.abs(
        actual_test_prices - persistence_predictions
    )

})

test_predictions.to_csv(
    OUTPUT_DIR / "svr_experiment_3_test_predictions.csv",
    index=False
)


# ============================================================
# TRAIN FINAL MODEL ON ALL AVAILABLE SAMPLES
# ============================================================

print("\nTraining final selected model on all usable observations...")

final_model = build_model(best_params)

final_model.fit(
    X[best_features],
    y
)

joblib.dump(
    final_model,
    OUTPUT_DIR / "svr_experiment_3_model.joblib"
)


# ============================================================
# RECURSIVE 7-DAY FORECAST
# ============================================================

print("\nGenerating recursive 7-day forecast...")

history_prices = (
    calendar_prices.to_numpy(dtype=float).tolist()
)

history_dates = calendar_prices.index.tolist()

forecast_rows = []

for day in range(1, FORECAST_DAYS + 1):

    last_date = pd.Timestamp(history_dates[-1])

    target_date = last_date + pd.Timedelta(days=1)

    features = calculate_features(
        history_prices,
        history_dates,
        target_date
    )

    feature_row = pd.DataFrame(
        [features]
    )[best_features]

    predicted_change = float(
        final_model.predict(feature_row)[0]
    )

    previous_price = history_prices[-1]

    predicted_price = (
        previous_price * (1 + predicted_change)
    )

    predicted_price = max(0.0, predicted_price)

    forecast_rows.append({

        "date": target_date.date().isoformat(),

        "previous_price": round(previous_price, 2),

        "predicted_percentage_change": round(
            predicted_change,
            6
        ),

        "predicted_modal_price": round(
            predicted_price,
            2
        )

    })

    history_prices.append(predicted_price)

    history_dates.append(target_date)


forecast_df = pd.DataFrame(forecast_rows)

forecast_df.to_csv(
    OUTPUT_DIR / "svr_experiment_3_forecast_7_days.csv",
    index=False
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {

    "experiment": "Experiment 3 - Controlled SVR Feature Comparison",

    "model_name": "Percentage-Change RBF SVR",

    "dataset": str(DATA_PATH),

    "market": "Sambhal",

    "commodity": "Onion",

    "target": (
        "(current_calendar_day_price - previous_calendar_day_price) "
        "/ previous_calendar_day_price"
    ),

    "training_rule": (
        "Only target rows with actual observations on both the target "
        "date and previous calendar date are used. Missing dates are "
        "forward-filled for historical features only. Feature "
        "generation starts after 31 calendar days."
    ),

    "kernel": "rbf",

    "selected_feature_set": best_feature_name,

    "selected_features": best_features,

    "feature_count": len(best_features),

    "best_parameters": best_params,

    "test_size": TEST_SIZE,

    "cv_splits": N_SPLITS,

    "usable_samples": len(X),

    "training_rows": len(X_train),

    "test_rows": len(X_test),

    "training_date_end": str(
        target_dates[split_index - 1].date()
    ),

    "test_date_start": str(
        test_dates[0].date()
    ),

    "cv_price_level_mae": best_score,

    "test_metrics": svr_metrics,

    "persistence_metrics": persistence_metrics,

    "mae_improvement_vs_persistence_percent": float(
        improvement
    ),

    "forecast_days": FORECAST_DAYS,

    "latest_observation_date": str(
        df["date"].max().date()
    )

}

with open(
    OUTPUT_DIR / "svr_experiment_3_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        config,
        file,
        indent=4,
        default=str
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 3 COMPLETE")
print("=" * 70)

print(f"\nSelected feature set: {best_feature_name}")

print(f"Selected features: {len(best_features)}")

print(f"Best parameters: {best_params}")

print(f"CV price-level MAE: Rs {best_score:.2f}")

print(f"Test MAE: Rs {svr_metrics['MAE']:.2f}")

print(f"Persistence MAE: Rs {persistence_metrics['MAE']:.2f}")

print(f"MAE improvement: {improvement:.2f}%")

print("\n7-day forecast:")

print(
    forecast_df.to_string(index=False)
)

print(f"\nOutput folder: {OUTPUT_DIR}")

print("\nGenerated files:")

print("- svr_experiment_3_all_cv_results.csv")
print("- svr_experiment_3_feature_comparison.csv")
print("- svr_experiment_3_test_predictions.csv")
print("- svr_experiment_3_model.joblib")
print("- svr_experiment_3_forecast_7_days.csv")
print("- svr_experiment_3_config.json")

print("\n" + "=" * 70)
