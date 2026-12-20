
import json
import warnings
from pathlib import Path
from itertools import combinations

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
    BASE_DIR / "data" / "research" / "sambhal_onion_daily.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "models" / "updated" /
    "svr_experiment_4_feature_engineering"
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
# ORIGINAL 24 BASELINE FEATURES
# ============================================================

BASELINE_FEATURES = [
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


# ============================================================
# ENGINEERED FEATURE GROUPS
# ============================================================

RELATIVE_PRICE_FEATURES = [
    "relative_mean_3",
    "relative_mean_7",
    "relative_mean_14",
    "relative_mean_30",
    "relative_median_7",
    "relative_median_14",
    "relative_range_7",
    "relative_range_14",
    "relative_range_30"
]

RETURN_VOLATILITY_FEATURES = [
    "return_5",
    "return_7",
    "return_14",
    "return_mean_3",
    "return_mean_7",
    "return_mean_14",
    "return_std_3",
    "return_std_7",
    "return_std_14",
    "coefficient_variation_7",
    "coefficient_variation_14",
    "coefficient_variation_30"
]

TREND_MOMENTUM_FEATURES = [
    "normalized_trend_7",
    "normalized_trend_14",
    "normalized_trend_30",
    "normalized_momentum_1",
    "normalized_momentum_3",
    "normalized_momentum_7",
    "normalized_acceleration",
    "direction_ratio_7",
    "direction_ratio_14",
    "direction_ratio_30",
    "price_position_7",
    "price_position_14",
    "price_position_30"
]

CALENDAR_FEATURES = [
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos"
]


# Each experiment uses the same original 24-feature baseline.
FEATURE_SETS = {
    "baseline_24": BASELINE_FEATURES,

    "relative_price": (
        BASELINE_FEATURES + RELATIVE_PRICE_FEATURES
    ),

    "return_volatility": (
        BASELINE_FEATURES + RETURN_VOLATILITY_FEATURES
    ),

    "trend_momentum": (
        BASELINE_FEATURES + TREND_MOMENTUM_FEATURES
    ),

    "cyclic_calendar": (
        BASELINE_FEATURES + CALENDAR_FEATURES
    ),

    "combined_engineered": (
        BASELINE_FEATURES
        + RELATIVE_PRICE_FEATURES
        + RETURN_VOLATILITY_FEATURES
        + TREND_MOMENTUM_FEATURES
        + CALENDAR_FEATURES
    )
}


# Same four parameter configurations as Experiment 3.
PARAM_CONFIGS = [
    {"C": 1, "epsilon": 0.2, "gamma": 0.005},
    {"C": 1, "epsilon": 0.3, "gamma": 0.002},
    {"C": 1, "epsilon": 0.1, "gamma": 0.005},
    {"C": 10, "epsilon": 0.2, "gamma": 0.002}
]


# ============================================================
# ORIGINAL + ENGINEERED FEATURE CALCULATION
#
# All features use historical prices up to the day BEFORE
# the target date. No target-day price is used as an input.
# ============================================================

def calculate_features(history_prices, history_dates, target_date):

    prices = np.asarray(history_prices, dtype=float)
    dates = pd.to_datetime(history_dates)
    target_date = pd.Timestamp(target_date)

    if len(prices) < 31:
        raise ValueError(
            "At least 31 calendar days of history are required."
        )

    if np.any(prices <= 0):
        raise ValueError(
            "Historical prices must be positive."
        )

    features = {}

    last_price = prices[-1]

    # --------------------------------------------------------
    # ORIGINAL BASELINE FEATURES
    # --------------------------------------------------------

    for lag in [1, 2, 3, 4, 5, 7, 10, 14, 21, 30]:
        features[f"lag_{lag}"] = prices[-lag]

    for window in [3, 5, 7, 14, 21, 30]:

        recent = prices[-window:]

        features[f"mean_{window}"] = np.mean(recent)
        features[f"median_{window}"] = np.median(recent)
        features[f"std_{window}"] = np.std(recent)
        features[f"range_{window}"] = (
            np.max(recent) - np.min(recent)
        )

    for period in [1, 2, 3, 5, 7, 14]:

        previous = prices[-period - 1]
        change = last_price - previous

        features[f"change_{period}"] = change

        features[f"return_{period}"] = (
            change / previous if previous != 0 else 0
        )

    change_1 = prices[-1] - prices[-2]
    change_2 = prices[-2] - prices[-3]
    change_3 = prices[-3] - prices[-4]

    features["momentum_1"] = change_1
    features["momentum_2"] = change_2
    features["momentum_3"] = change_3

    features["acceleration_1"] = change_1 - change_2
    features["acceleration_2"] = change_2 - change_3
    features["momentum_change"] = change_1 - change_3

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

    features["consecutive_direction"] = (
        consecutive_direction
    )

    for window in [3, 7, 14, 30]:

        recent = prices[-window:]

        features[f"trend_{window}"] = (
            recent[-1] - recent[0]
        ) / (window - 1)

    for window in [7, 14, 30]:

        recent = prices[-window:]

        features[f"price_vs_mean_{window}"] = (
            last_price - np.mean(recent)
        )

        features[f"price_vs_median_{window}"] = (
            last_price - np.median(recent)
        )

    for window in [7, 14, 30]:

        changes = np.diff(prices[-window:])

        features[f"volatility_{window}"] = (
            np.std(changes)
        )

        features[f"absolute_volatility_{window}"] = (
            np.mean(np.abs(changes))
        )

    features["last_absolute_change"] = abs(change_1)

    features["last_percentage_change"] = (
        change_1 / prices[-2]
        if prices[-2] != 0 else 0
    )

    features["largest_recent_change"] = (
        np.max(np.abs(recent_changes))
    )

    features["price_range_7"] = (
        np.max(prices[-7:]) - np.min(prices[-7:])
    )

    features["day_of_week"] = target_date.dayofweek
    features["month"] = target_date.month
    features["day_of_year"] = target_date.dayofyear

    features["day_of_year_sin"] = np.sin(
        2 * np.pi * target_date.dayofyear / 365.25
    )

    features["day_of_year_cos"] = np.cos(
        2 * np.pi * target_date.dayofyear / 365.25
    )

    # --------------------------------------------------------
    # GROUP 1: RELATIVE PRICE FEATURES
    # --------------------------------------------------------

    for window in [3, 7, 14, 30]:

        recent = prices[-window:]
        rolling_mean = np.mean(recent)

        features[f"relative_mean_{window}"] = (
            last_price / rolling_mean - 1
            if rolling_mean != 0 else 0
        )

    for window in [7, 14]:

        rolling_median = np.median(prices[-window:])

        features[f"relative_median_{window}"] = (
            last_price / rolling_median - 1
            if rolling_median != 0 else 0
        )

    for window in [7, 14, 30]:

        recent = prices[-window:]

        features[f"relative_range_{window}"] = (
            (np.max(recent) - np.min(recent))
            / last_price
        )

    # --------------------------------------------------------
    # GROUP 2: RETURNS AND VOLATILITY
    # --------------------------------------------------------

    for period in [5, 7, 14]:

        previous = prices[-period - 1]

        features[f"return_{period}"] = (
            last_price / previous - 1
            if previous != 0 else 0
        )

    for window in [3, 7, 14]:

        recent = prices[-(window + 1):]

        daily_returns = (
            np.diff(recent) / recent[:-1]
        )

        features[f"return_mean_{window}"] = (
            np.mean(daily_returns)
        )

        features[f"return_std_{window}"] = (
            np.std(daily_returns)
        )

    for window in [7, 14, 30]:

        recent = prices[-window:]

        rolling_mean = np.mean(recent)
        rolling_std = np.std(recent)

        features[f"coefficient_variation_{window}"] = (
            rolling_std / rolling_mean
            if rolling_mean != 0 else 0
        )

    # --------------------------------------------------------
    # GROUP 3: NORMALIZED TREND AND MOMENTUM
    # --------------------------------------------------------

    for window in [7, 14, 30]:

        recent = prices[-window:]

        total_return = (
            recent[-1] / recent[0] - 1
            if recent[0] != 0 else 0
        )

        features[f"normalized_trend_{window}"] = (
            total_return / (window - 1)
        )

    for period in [1, 3, 7]:

        previous = prices[-period - 1]

        features[f"normalized_momentum_{period}"] = (
            last_price / previous - 1
            if previous != 0 else 0
        )

    features["normalized_acceleration"] = (
        (change_1 - change_2) / last_price
    )

    for window in [7, 14, 30]:

        changes = np.diff(prices[-(window + 1):])

        positive = np.sum(changes > 0)
        negative = np.sum(changes < 0)

        features[f"direction_ratio_{window}"] = (
            (positive - negative) / window
        )

        recent = prices[-window:]

        price_min = np.min(recent)
        price_max = np.max(recent)

        denominator = price_max - price_min

        features[f"price_position_{window}"] = (
            (last_price - price_min) / denominator
            if denominator != 0 else 0.5
        )

    # --------------------------------------------------------
    # GROUP 4: CYCLIC CALENDAR FEATURES
    # --------------------------------------------------------

    features["day_of_week_sin"] = np.sin(
        2 * np.pi * target_date.dayofweek / 7
    )

    features["day_of_week_cos"] = np.cos(
        2 * np.pi * target_date.dayofweek / 7
    )

    features["month_sin"] = np.sin(
        2 * np.pi * (target_date.month - 1) / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * (target_date.month - 1) / 12
    )

    # Retained for compatibility with the original feature logic.
    features["days_since_last_observation"] = (
        target_date - dates[-1]
    ).days

    return features


# ============================================================
# CREATE CALENDAR-ALIGNED DATASET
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

    # Missing dates are filled only for historical feature creation.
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

    # Preserve the original 31-day warm-up rule.
    for i in range(31, len(calendar)):

        # Target and previous calendar day must both be observed.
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
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    if X.empty:
        raise ValueError(
            "No usable samples were created."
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
    X_train,
    y_train,
    previous_train_prices,
    params
):

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    fold_maes = []

    for train_indices, validation_indices in splitter.split(
        X_train
    ):

        X_fold_train = X_train.iloc[train_indices]
        X_fold_validation = X_train.iloc[validation_indices]

        y_fold_train = y_train[train_indices]
        y_fold_validation = y_train[validation_indices]

        previous_validation_prices = (
            previous_train_prices[validation_indices]
        )

        model = build_model(params)

        model.fit(
            X_fold_train,
            y_fold_train
        )

        predicted_changes = model.predict(
            X_fold_validation
        )

        actual_prices = (
            previous_validation_prices
            * (1 + y_fold_validation)
        )

        predicted_prices = (
            previous_validation_prices
            * (1 + predicted_changes)
        )

        fold_mae = mean_absolute_error(
            actual_prices,
            predicted_prices
        )

        fold_maes.append(float(fold_mae))

    return fold_maes


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EXPERIMENT 4: SVR FEATURE ENGINEERING")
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
        f"Missing columns: {sorted(missing_columns)}"
    )

df["market"] = (
    df["market"].astype(str).str.strip()
)

df["commodity"] = (
    df["commodity"].astype(str).str.strip()
)

df["date"] = pd.to_datetime(
    df["date"], errors="coerce"
)

df["modal_price"] = pd.to_numeric(
    df["modal_price"], errors="coerce"
)

df = df[
    (df["market"].str.casefold() == "sambhal")
    &
    (df["commodity"].str.casefold() == "onion")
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
        "No valid Sambhal Onion data found."
    )

if df["date"].duplicated().any():
    raise ValueError(
        "Duplicate dates found in the daily dataset."
    )

print(f"\nDataset: {DATA_PATH}")
print(f"Observations: {len(df)}")
print(
    f"Date range: {df['date'].min().date()} "
    f"to {df['date'].max().date()}"
)

gap_days = df["date"].diff().dt.days

print(
    "Calendar gaps greater than one day:",
    int((gap_days > 1).sum())
)


# ============================================================
# PREPARE DATA AND VALIDATE ALIGNMENT
# ============================================================

(
    X_all,
    y,
    target_dates,
    previous_prices,
    calendar_prices
) = create_dataset(df)

split_index = int(
    len(X_all) * (1 - TEST_SIZE)
)

X_train_all = X_all.iloc[:split_index].copy()
X_test_all = X_all.iloc[split_index:].copy()

y_train = y[:split_index]
y_test = y[split_index:]

previous_train_prices = previous_prices[:split_index]
previous_test_prices = previous_prices[split_index:]

test_dates = target_dates[split_index:]

actual_test_prices = (
    previous_test_prices * (1 + y_test)
)

print("\n" + "=" * 70)
print("BASELINE ALIGNMENT VALIDATION")
print("=" * 70)

print(f"Usable samples : {len(X_all)}")
print(f"Training rows  : {len(X_train_all)}")
print(f"Test rows      : {len(X_test_all)}")
print(f"Test starts    : {test_dates[0].date()}")

if len(X_all) != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} samples, "
        f"but obtained {len(X_all)}."
    )

if len(X_train_all) != EXPECTED_TRAIN:
    raise ValueError(
        f"Expected {EXPECTED_TRAIN} training rows, "
        f"but obtained {len(X_train_all)}."
    )

if len(X_test_all) != EXPECTED_TEST:
    raise ValueError(
        f"Expected {EXPECTED_TEST} test rows, "
        f"but obtained {len(X_test_all)}."
    )

if str(test_dates[0].date()) != EXPECTED_TEST_START:
    raise ValueError(
        f"Expected test start {EXPECTED_TEST_START}, "
        f"but obtained {test_dates[0].date()}."
    )

print("\nSUCCESS: Experiment 4 matches the original baseline.")


# ============================================================
# VALIDATE FEATURE SETS
# ============================================================

print("\nFeature sets:")

for name, feature_list in FEATURE_SETS.items():

    missing = [
        feature for feature in feature_list
        if feature not in X_all.columns
    ]

    if missing:
        raise ValueError(
            f"{name} has missing features: {missing}"
        )

    print(
        f"{name}: {len(feature_list)} features"
    )


# ============================================================
# ORIGINAL BASELINE REFERENCE
#
# This is evaluated with the original baseline parameters.
# It is NOT used to select the Experiment 4 feature set.
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL BASELINE REFERENCE")
print("=" * 70)

original_baseline_params = {
    "C": 1,
    "epsilon": 0.2,
    "gamma": 0.005
}

baseline_model = build_model(
    original_baseline_params
)

baseline_model.fit(
    X_train_all[BASELINE_FEATURES],
    y_train
)

baseline_predicted_changes = baseline_model.predict(
    X_test_all[BASELINE_FEATURES]
)

baseline_predicted_prices = (
    previous_test_prices
    * (1 + baseline_predicted_changes)
)

baseline_metrics = calculate_metrics(
    actual_test_prices,
    baseline_predicted_prices
)

persistence_predictions = previous_test_prices.copy()

persistence_metrics = calculate_metrics(
    actual_test_prices,
    persistence_predictions
)

print(
    "Original baseline parameters:",
    original_baseline_params
)

print(
    f"Original baseline test MAE: "
    f"Rs {baseline_metrics['MAE']:.2f}"
)

print(
    f"Persistence test MAE: "
    f"Rs {persistence_metrics['MAE']:.2f}"
)


# ============================================================
# CONTROLLED FEATURE-ENGINEERING EXPERIMENT
# ============================================================

print("\n" + "=" * 70)
print("STARTING CONTROLLED FEATURE ENGINEERING")
print("=" * 70)

cv_records = []
summary_records = []

total_combinations = (
    len(FEATURE_SETS) * len(PARAM_CONFIGS)
)

combination_number = 0

best_result = None
best_cv_mae = float("inf")

for feature_set_name, feature_list in FEATURE_SETS.items():

    X_train = X_train_all[feature_list].copy()

    for params in PARAM_CONFIGS:

        combination_number += 1

        print("\n" + "-" * 70)
        print(
            f"Combination {combination_number}/"
            f"{total_combinations}"
        )

        print(f"Feature set: {feature_set_name}")
        print(f"Feature count: {len(feature_list)}")
        print(f"Parameters: {params}")

        fold_maes = evaluate_cv(
            X_train,
            y_train,
            previous_train_prices,
            params
        )

        mean_cv_mae = float(
            np.mean(fold_maes)
        )

        std_cv_mae = float(
            np.std(fold_maes)
        )

        print(
            "Fold price-level MAEs:",
            [round(value, 2) for value in fold_maes]
        )

        print(
            f"Mean CV price-level MAE: "
            f"Rs {mean_cv_mae:.2f}"
        )

        print(
            f"CV standard deviation: "
            f"Rs {std_cv_mae:.2f}"
        )

        record = {
            "feature_set": feature_set_name,
            "feature_count": len(feature_list),
            "C": params["C"],
            "epsilon": params["epsilon"],
            "gamma": params["gamma"],
            "mean_cv_price_mae": mean_cv_mae,
            "std_cv_price_mae": std_cv_mae
        }

        for fold_number, fold_mae in enumerate(
            fold_maes, start=1
        ):
            record[f"fold_{fold_number}_mae"] = fold_mae

        cv_records.append(record)

        summary_records.append({
            "feature_set": feature_set_name,
            "feature_count": len(feature_list),
            "C": params["C"],
            "epsilon": params["epsilon"],
            "gamma": params["gamma"],
            "mean_cv_price_mae": mean_cv_mae,
            "std_cv_price_mae": std_cv_mae
        })

        if mean_cv_mae < best_cv_mae:

            best_cv_mae = mean_cv_mae

            best_result = {
                "feature_set": feature_set_name,
                "features": feature_list.copy(),
                "parameters": params.copy(),
                "fold_maes": fold_maes.copy(),
                "mean_cv_mae": mean_cv_mae,
                "std_cv_mae": std_cv_mae
            }


# ============================================================
# SAVE CROSS-VALIDATION RESULTS
# ============================================================

cv_df = pd.DataFrame(cv_records)

cv_df = cv_df.sort_values(
    "mean_cv_price_mae"
).reset_index(drop=True)

cv_df.to_csv(
    OUTPUT_DIR / "svr_experiment_4_all_cv_results.csv",
    index=False
)

summary_df = pd.DataFrame(summary_records)

summary_df = summary_df.sort_values(
    "mean_cv_price_mae"
).reset_index(drop=True)

summary_df.to_csv(
    OUTPUT_DIR / "svr_experiment_4_feature_comparison.csv",
    index=False
)


# ============================================================
# BEST CV CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("BEST CROSS-VALIDATION CONFIGURATION")
print("=" * 70)

print("Feature set:", best_result["feature_set"])
print("Feature count:", len(best_result["features"]))
print("Parameters:", best_result["parameters"])

print(
    f"CV price-level MAE: "
    f"Rs {best_result['mean_cv_mae']:.2f}"
)


# ============================================================
# HELD-OUT TEST EVALUATION
#
# Only the CV-selected Experiment 4 configuration is evaluated
# as the selected engineered model on the untouched test set.
# ============================================================

print("\nEvaluating selected model on untouched test data...")

selected_features = best_result["features"]
selected_params = best_result["parameters"]

selected_model = build_model(
    selected_params
)

selected_model.fit(
    X_train_all[selected_features],
    y_train
)

predicted_test_changes = selected_model.predict(
    X_test_all[selected_features]
)

predicted_test_prices = (
    previous_test_prices
    * (1 + predicted_test_changes)
)

selected_metrics = calculate_metrics(
    actual_test_prices,
    predicted_test_prices
)

print("\n" + "=" * 70)
print("HELD-OUT TEST RESULTS")
print("=" * 70)

print("\nOriginal baseline:")
print(
    f"MAE:  Rs {baseline_metrics['MAE']:.2f}"
)
print(
    f"RMSE: Rs {baseline_metrics['RMSE']:.2f}"
)
print(
    f"MAPE: {baseline_metrics['MAPE']:.2f}%"
)

print("\nExperiment 4 selected SVR:")
print(
    f"MAE:  Rs {selected_metrics['MAE']:.2f}"
)
print(
    f"RMSE: Rs {selected_metrics['RMSE']:.2f}"
)
print(
    f"MAPE: {selected_metrics['MAPE']:.2f}%"
)

print("\nPersistence baseline:")
print(
    f"MAE:  Rs {persistence_metrics['MAE']:.2f}"
)
print(
    f"RMSE: Rs {persistence_metrics['RMSE']:.2f}"
)
print(
    f"MAPE: {persistence_metrics['MAPE']:.2f}%"
)

improvement_vs_original = (
    (
        baseline_metrics["MAE"]
        - selected_metrics["MAE"]
    )
    / baseline_metrics["MAE"] * 100
    if baseline_metrics["MAE"] != 0 else 0
)

improvement_vs_persistence = (
    (
        persistence_metrics["MAE"]
        - selected_metrics["MAE"]
    )
    / persistence_metrics["MAE"] * 100
    if persistence_metrics["MAE"] != 0 else 0
)

print(
    "\nMAE improvement vs original baseline: "
    f"{improvement_vs_original:.2f}%"
)

print(
    "MAE improvement vs persistence: "
    f"{improvement_vs_persistence:.2f}%"
)

if selected_metrics["MAE"] < baseline_metrics["MAE"]:
    print(
        "\nRESULT: Experiment 4 improved over the "
        "original baseline."
    )
else:
    print(
        "\nRESULT: Experiment 4 did not improve over "
        "the original baseline."
    )


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_predictions = pd.DataFrame({
    "date": test_dates,
    "actual_modal_price": actual_test_prices,
    "previous_actual_price": previous_test_prices,
    "actual_percentage_change": y_test,
    "baseline_prediction": baseline_predicted_prices,
    "experiment_4_prediction": predicted_test_prices,
    "persistence_prediction": persistence_predictions,
    "baseline_absolute_error": np.abs(
        actual_test_prices - baseline_predicted_prices
    ),
    "experiment_4_absolute_error": np.abs(
        actual_test_prices - predicted_test_prices
    ),
    "persistence_absolute_error": np.abs(
        actual_test_prices - persistence_predictions
    )
})

test_predictions.to_csv(
    OUTPUT_DIR / "svr_experiment_4_test_predictions.csv",
    index=False
)


# ============================================================
# TRAIN FINAL SELECTED MODEL ON ALL OBSERVATIONS
# ============================================================

print("\nTraining final selected model on all usable observations...")

final_model = build_model(
    selected_params
)

final_model.fit(
    X_all[selected_features],
    y
)

joblib.dump(
    final_model,
    OUTPUT_DIR / "svr_experiment_4_model.joblib"
)


# ============================================================
# RECURSIVE 7-CALENDAR-DAY FORECAST
# ============================================================

print("\nGenerating recursive 7-day forecast...")

history_prices = (
    calendar_prices.to_numpy(dtype=float).tolist()
)

history_dates = (
    calendar_prices.index.tolist()
)

forecast_rows = []

for day in range(1, FORECAST_DAYS + 1):

    last_date = pd.Timestamp(
        history_dates[-1]
    )

    target_date = (
        last_date + pd.Timedelta(days=1)
    )

    features = calculate_features(
        history_prices,
        history_dates,
        target_date
    )

    feature_row = pd.DataFrame(
        [features],
        columns=selected_features
    )

    feature_row = feature_row.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    predicted_change = float(
        final_model.predict(feature_row)[0]
    )

    previous_price = history_prices[-1]

    predicted_price = (
        previous_price * (1 + predicted_change)
    )

    predicted_price = max(
        0.0, predicted_price
    )

    forecast_rows.append({
        "date": target_date.date().isoformat(),
        "previous_price": round(previous_price, 2),
        "predicted_percentage_change": round(
            predicted_change, 6
        ),
        "predicted_modal_price": round(
            predicted_price, 2
        )
    })

    history_prices.append(predicted_price)
    history_dates.append(target_date)

forecast_df = pd.DataFrame(
    forecast_rows
)

forecast_df.to_csv(
    OUTPUT_DIR / "svr_experiment_4_forecast_7_days.csv",
    index=False
)

print("\n7-day forecast:")
print(
    forecast_df.to_string(index=False)
)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "experiment": 4,
    "model_name": "Feature-Engineered Percentage-Change RBF SVR",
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
        "forward-filled for historical features only."
    ),

    "alignment": {
        "usable_samples": len(X_all),
        "training_rows": len(X_train_all),
        "test_rows": len(X_test_all),
        "test_start": str(test_dates[0].date())
    },

    "kernel": "rbf",

    "baseline_reference": {
        "features": BASELINE_FEATURES,
        "parameters": original_baseline_params,
        "test_metrics": baseline_metrics
    },

    "selected_experiment_4": {
        "feature_set": best_result["feature_set"],
        "features": selected_features,
        "feature_count": len(selected_features),
        "parameters": selected_params,
        "mean_cv_price_mae": best_result["mean_cv_mae"],
        "std_cv_price_mae": best_result["std_cv_mae"],
        "fold_maes": best_result["fold_maes"],
        "test_metrics": selected_metrics
    },

    "persistence_metrics": persistence_metrics,

    "improvement_vs_original_baseline_percent": (
        float(improvement_vs_original)
    ),

    "improvement_vs_persistence_percent": (
        float(improvement_vs_persistence)
    ),

    "forecast_days": FORECAST_DAYS,

    "latest_observation_date": str(
        df["date"].max().date()
    )
}

with open(
    OUTPUT_DIR / "svr_experiment_4_config.json",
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
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 4 COMPLETE")
print("=" * 70)

print(
    "Selected feature set:",
    best_result["feature_set"]
)

print(
    "Selected feature count:",
    len(selected_features)
)

print(
    "Selected parameters:",
    selected_params
)

print(
    f"Original baseline MAE: "
    f"Rs {baseline_metrics['MAE']:.2f}"
)

print(
    f"Experiment 4 MAE: "
    f"Rs {selected_metrics['MAE']:.2f}"
)

print(
    f"Improvement over baseline: "
    f"{improvement_vs_original:.2f}%"
)

print(f"\nOutput folder: {OUTPUT_DIR}")

print("- svr_experiment_4_all_cv_results.csv")
print("- svr_experiment_4_feature_comparison.csv")
print("- svr_experiment_4_test_predictions.csv")
print("- svr_experiment_4_model.joblib")
print("- svr_experiment_4_forecast_7_days.csv")
print("- svr_experiment_4_config.json")
