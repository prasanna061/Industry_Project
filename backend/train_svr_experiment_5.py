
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
    BASE_DIR / "data" / "research" / "sambhal_onion_daily.csv"
)

OUTPUT_DIR = (
    BASE_DIR / "models" / "updated" /
    "svr_experiment_5_seasonal"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SAMPLES = 2379
EXPECTED_TRAIN = 1903
EXPECTED_TEST = 476
EXPECTED_TEST_START = "2024-06-25"

N_SPLITS = 5
FORECAST_DAYS = 7


# ============================================================
# ORIGINAL BASELINE FEATURES
# ============================================================

BASELINE_FEATURES = [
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
]


# ============================================================
# SEASONAL FEATURE GROUPS
# ============================================================

CALENDAR_FEATURES = [
    "month_sin",
    "month_cos",
    "quarter_sin",
    "quarter_cos"
]

SAME_MONTH_FEATURES = [
    "same_month_mean_3y",
    "same_month_median_3y",
    "same_month_std_3y",
    "same_month_count_3y",
    "same_month_last_year_mean",
    "same_month_two_year_mean",
    "same_month_yearly_change",
    "same_month_relative_7"
]

SEASONAL_COMBINED_FEATURES = (
    CALENDAR_FEATURES + SAME_MONTH_FEATURES
)


FEATURE_SETS = {
    "baseline_24": BASELINE_FEATURES,

    "seasonal_calendar": (
        BASELINE_FEATURES + CALENDAR_FEATURES
    ),

    "same_month_history": (
        BASELINE_FEATURES + SAME_MONTH_FEATURES
    ),

    "combined_seasonal": (
        BASELINE_FEATURES + SEASONAL_COMBINED_FEATURES
    )
}


# Same parameter configurations used in Experiments 3 and 4.
PARAM_CONFIGS = [
    {"C": 1, "epsilon": 0.2, "gamma": 0.005},
    {"C": 1, "epsilon": 0.3, "gamma": 0.002},
    {"C": 1, "epsilon": 0.1, "gamma": 0.005},
    {"C": 10, "epsilon": 0.2, "gamma": 0.002}
]


# ============================================================
# FEATURE CALCULATION
# ============================================================

def calculate_features(
    history_prices,
    history_dates,
    target_date,
    seasonal_history
):

    prices = np.asarray(history_prices, dtype=float)
    dates = pd.to_datetime(history_dates)
    target_date = pd.Timestamp(target_date)

    if len(prices) < 31:
        raise ValueError(
            "At least 31 days of history are required."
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

        features[f"volatility_{window}"] = np.std(changes)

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
    # SEASONAL CALENDAR FEATURES
    # --------------------------------------------------------

    month_position = target_date.month - 1

    features["month_sin"] = np.sin(
        2 * np.pi * month_position / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * month_position / 12
    )

    quarter_position = (target_date.month - 1) // 3

    features["quarter_sin"] = np.sin(
        2 * np.pi * quarter_position / 4
    )

    features["quarter_cos"] = np.cos(
        2 * np.pi * quarter_position / 4
    )

    # --------------------------------------------------------
    # HISTORICAL SAME-MONTH FEATURES
    #
    # Only observations strictly before target_date are used.
    # No future information is included.
    # --------------------------------------------------------

    seasonal_history = seasonal_history[
        seasonal_history.index < target_date
    ].copy()

    same_month = seasonal_history[
        seasonal_history.index.month == target_date.month
    ]

    three_year_cutoff = (
        target_date - pd.DateOffset(years=3)
    )

    same_month_3y = same_month[
        same_month.index >= three_year_cutoff
    ]

    last_year = same_month[
        same_month.index.year == target_date.year - 1
    ]

    two_years_ago = same_month[
        same_month.index.year == target_date.year - 2
    ]

    # Three-year same-month statistics.
    if len(same_month_3y) > 0:

        seasonal_mean = float(same_month_3y.mean())
        seasonal_median = float(same_month_3y.median())
        seasonal_std = float(same_month_3y.std())

        if not np.isfinite(seasonal_std):
            seasonal_std = 0.0

    else:

        seasonal_mean = 0.0
        seasonal_median = 0.0
        seasonal_std = 0.0

    features["same_month_mean_3y"] = seasonal_mean
    features["same_month_median_3y"] = seasonal_median
    features["same_month_std_3y"] = seasonal_std
    features["same_month_count_3y"] = len(same_month_3y)

    # Same month in the previous year.
    last_year_mean = (
        float(last_year.mean())
        if len(last_year) > 0 else 0.0
    )

    features["same_month_last_year_mean"] = (
        last_year_mean
    )

    # Same month two years ago.
    two_year_mean = (
        float(two_years_ago.mean())
        if len(two_years_ago) > 0 else 0.0
    )

    features["same_month_two_year_mean"] = (
        two_year_mean
    )

    # Compare previous year's month against the year before it.
    features["same_month_yearly_change"] = (
        last_year_mean / two_year_mean - 1
        if last_year_mean > 0 and two_year_mean > 0
        else 0.0
    )

    # Compare current short-term price level with seasonal average.
    recent_mean = float(np.mean(prices[-7:]))

    features["same_month_relative_7"] = (
        recent_mean / seasonal_mean - 1
        if seasonal_mean > 0 else 0.0
    )

    return features


# ============================================================
# CREATE DATASET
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

    calendar_prices = observed.reindex(
        calendar
    ).ffill()

    is_observed = pd.Series(
        calendar.isin(observed.index),
        index=calendar
    )

    prices = calendar_prices.to_numpy(dtype=float)
    dates = calendar.to_numpy()

    rows = []
    targets = []
    target_dates = []
    previous_prices = []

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

        target_date = pd.Timestamp(dates[i])

        # Only real historical observations before target date.
        seasonal_history = observed[
            observed.index < target_date
        ]

        features = calculate_features(
            prices[:i],
            dates[:i],
            target_date,
            seasonal_history
        )

        percentage_change = (
            current_price - previous_price
        ) / previous_price

        rows.append(features)
        targets.append(percentage_change)
        target_dates.append(target_date)
        previous_prices.append(previous_price)

    X = pd.DataFrame(rows)

    X = X.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return (
        X,
        np.asarray(targets, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float),
        calendar_prices,
        observed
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

    return {
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),

        "RMSE": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),

        "MAPE": float(
            np.mean(
                np.abs(
                    (actual - predicted)
                    / np.maximum(np.abs(actual), 1)
                )
            ) * 100
        )
    }


# ============================================================
# CROSS-VALIDATION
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

    for train_idx, validation_idx in splitter.split(X_train):

        model = build_model(params)

        model.fit(
            X_train.iloc[train_idx],
            y_train[train_idx]
        )

        predicted_changes = model.predict(
            X_train.iloc[validation_idx]
        )

        actual_prices = (
            previous_train_prices[validation_idx]
            * (1 + y_train[validation_idx])
        )

        predicted_prices = (
            previous_train_prices[validation_idx]
            * (1 + predicted_changes)
        )

        fold_maes.append(
            float(
                mean_absolute_error(
                    actual_prices,
                    predicted_prices
                )
            )
        )

    return fold_maes


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("EXPERIMENT 5: SEASONAL FEATURE ENGINEERING FOR RBF SVR")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

required = {
    "market",
    "commodity",
    "date",
    "modal_price"
}

missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

df["market"] = df["market"].astype(str).str.strip()
df["commodity"] = df["commodity"].astype(str).str.strip()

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
        "No valid Sambhal Onion observations found."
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


# ============================================================
# PREPARE AND VALIDATE DATA
# ============================================================

(
    X_all,
    y,
    target_dates,
    previous_prices,
    calendar_prices,
    observed
) = create_dataset(df)

split_index = int(len(X_all) * 0.80)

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

print("Usable samples :", len(X_all))
print("Training rows  :", len(X_train_all))
print("Test rows      :", len(X_test_all))
print("Test starts    :", test_dates[0].date())

if len(X_all) != EXPECTED_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} samples, "
        f"got {len(X_all)}."
    )

if len(X_train_all) != EXPECTED_TRAIN:
    raise ValueError(
        f"Expected {EXPECTED_TRAIN} training rows, "
        f"got {len(X_train_all)}."
    )

if len(X_test_all) != EXPECTED_TEST:
    raise ValueError(
        f"Expected {EXPECTED_TEST} test rows, "
        f"got {len(X_test_all)}."
    )

if str(test_dates[0].date()) != EXPECTED_TEST_START:
    raise ValueError(
        f"Expected test start {EXPECTED_TEST_START}, "
        f"got {test_dates[0].date()}."
    )

print("\nSUCCESS: Dataset matches the original baseline.")


# Validate all feature sets.
for name, features in FEATURE_SETS.items():

    missing_features = [
        f for f in features if f not in X_all.columns
    ]

    if missing_features:
        raise ValueError(
            f"{name} is missing features: {missing_features}"
        )

    print(f"{name}: {len(features)} features")


# ============================================================
# ORIGINAL BASELINE REFERENCE
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL BASELINE REFERENCE")
print("=" * 70)

baseline_params = {
    "C": 1,
    "epsilon": 0.2,
    "gamma": 0.005
}

baseline_model = build_model(
    baseline_params
)

baseline_model.fit(
    X_train_all[BASELINE_FEATURES],
    y_train
)

baseline_changes = baseline_model.predict(
    X_test_all[BASELINE_FEATURES]
)

baseline_prices = (
    previous_test_prices * (1 + baseline_changes)
)

baseline_metrics = calculate_metrics(
    actual_test_prices,
    baseline_prices
)

persistence_prices = previous_test_prices.copy()

persistence_metrics = calculate_metrics(
    actual_test_prices,
    persistence_prices
)

print("Baseline parameters:", baseline_params)

print(
    f"Original baseline MAE: "
    f"Rs {baseline_metrics['MAE']:.2f}"
)

print(
    f"Persistence MAE: "
    f"Rs {persistence_metrics['MAE']:.2f}"
)


# ============================================================
# CONTROLLED SEASONAL EXPERIMENT
# ============================================================

print("\n" + "=" * 70)
print("STARTING SEASONAL CROSS-VALIDATION")
print("=" * 70)

records = []

best_result = None
best_cv_mae = float("inf")

total = len(FEATURE_SETS) * len(PARAM_CONFIGS)
counter = 0

for feature_set_name, features in FEATURE_SETS.items():

    X_train = X_train_all[features].copy()

    for params in PARAM_CONFIGS:

        counter += 1

        print("\n" + "-" * 70)
        print(f"Combination {counter}/{total}")
        print("Feature set:", feature_set_name)
        print("Feature count:", len(features))
        print("Parameters:", params)

        fold_maes = evaluate_cv(
            X_train,
            y_train,
            previous_train_prices,
            params
        )

        mean_cv_mae = float(np.mean(fold_maes))
        std_cv_mae = float(np.std(fold_maes))

        print(
            "Fold MAEs:",
            [round(x, 2) for x in fold_maes]
        )

        print(
            f"Mean CV price-level MAE: Rs {mean_cv_mae:.2f}"
        )

        record = {
            "feature_set": feature_set_name,
            "feature_count": len(features),
            "C": params["C"],
            "epsilon": params["epsilon"],
            "gamma": params["gamma"],
            "mean_cv_price_mae": mean_cv_mae,
            "std_cv_price_mae": std_cv_mae
        }

        for i, value in enumerate(fold_maes, start=1):
            record[f"fold_{i}_mae"] = value

        records.append(record)

        if mean_cv_mae < best_cv_mae:

            best_cv_mae = mean_cv_mae

            best_result = {
                "feature_set": feature_set_name,
                "features": features.copy(),
                "parameters": params.copy(),
                "fold_maes": fold_maes.copy(),
                "mean_cv_mae": mean_cv_mae,
                "std_cv_mae": std_cv_mae
            }


# ============================================================
# SAVE CV RESULTS
# ============================================================

cv_df = pd.DataFrame(records)

cv_df = cv_df.sort_values(
    "mean_cv_price_mae"
).reset_index(drop=True)

cv_df.to_csv(
    OUTPUT_DIR / "svr_experiment_5_all_cv_results.csv",
    index=False
)

feature_comparison = (
    cv_df.groupby("feature_set", as_index=False)
    .agg(
        best_cv_mae=("mean_cv_price_mae", "min"),
        average_cv_mae=("mean_cv_price_mae", "mean"),
        feature_count=("feature_count", "first")
    )
    .sort_values("best_cv_mae")
)

feature_comparison.to_csv(
    OUTPUT_DIR / "svr_experiment_5_feature_comparison.csv",
    index=False
)


# ============================================================
# SELECTED CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("BEST CROSS-VALIDATION CONFIGURATION")
print("=" * 70)

print("Feature set:", best_result["feature_set"])
print("Feature count:", len(best_result["features"]))
print("Parameters:", best_result["parameters"])

print(
    f"CV price-level MAE: Rs {best_result['mean_cv_mae']:.2f}"
)


# ============================================================
# UNTOUCHED TEST EVALUATION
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

selected_changes = selected_model.predict(
    X_test_all[selected_features]
)

selected_prices = (
    previous_test_prices * (1 + selected_changes)
)

selected_metrics = calculate_metrics(
    actual_test_prices,
    selected_prices
)

print("\n" + "=" * 70)
print("HELD-OUT TEST RESULTS")
print("=" * 70)

print("\nOriginal baseline:")
print(f"MAE:  Rs {baseline_metrics['MAE']:.2f}")
print(f"RMSE: Rs {baseline_metrics['RMSE']:.2f}")
print(f"MAPE: {baseline_metrics['MAPE']:.2f}%")

print("\nExperiment 5 selected SVR:")
print(f"MAE:  Rs {selected_metrics['MAE']:.2f}")
print(f"RMSE: Rs {selected_metrics['RMSE']:.2f}")
print(f"MAPE: {selected_metrics['MAPE']:.2f}%")

print("\nPersistence:")
print(f"MAE:  Rs {persistence_metrics['MAE']:.2f}")
print(f"RMSE: Rs {persistence_metrics['RMSE']:.2f}")
print(f"MAPE: {persistence_metrics['MAPE']:.2f}%")


improvement_vs_baseline = (
    (baseline_metrics["MAE"] - selected_metrics["MAE"])
    / baseline_metrics["MAE"] * 100
)

improvement_vs_persistence = (
    (persistence_metrics["MAE"] - selected_metrics["MAE"])
    / persistence_metrics["MAE"] * 100
)

print(
    "\nMAE improvement vs original baseline: "
    f"{improvement_vs_baseline:.2f}%"
)

print(
    "MAE improvement vs persistence: "
    f"{improvement_vs_persistence:.2f}%"
)

if selected_metrics["MAE"] < baseline_metrics["MAE"]:

    print(
        "\nRESULT: Experiment 5 improved over the original baseline."
    )

else:

    print(
        "\nRESULT: Experiment 5 DID NOT improve over the original baseline."
    )


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_predictions = pd.DataFrame({
    "date": test_dates,
    "actual_modal_price": actual_test_prices,
    "previous_actual_price": previous_test_prices,
    "actual_percentage_change": y_test,
    "baseline_prediction": baseline_prices,
    "experiment_5_prediction": selected_prices,
    "persistence_prediction": persistence_prices,
    "baseline_absolute_error": np.abs(
        actual_test_prices - baseline_prices
    ),
    "experiment_5_absolute_error": np.abs(
        actual_test_prices - selected_prices
    ),
    "persistence_absolute_error": np.abs(
        actual_test_prices - persistence_prices
    )
})

test_predictions.to_csv(
    OUTPUT_DIR / "svr_experiment_5_test_predictions.csv",
    index=False
)


# ============================================================
# TRAIN FINAL SELECTED MODEL ON ALL OBSERVATIONS
# ============================================================

print("\nTraining final selected model on all observations...")

final_model = build_model(
    selected_params
)

final_model.fit(
    X_all[selected_features],
    y
)

joblib.dump(
    final_model,
    OUTPUT_DIR / "svr_experiment_5_model.joblib"
)


# ============================================================
# RECURSIVE 7-DAY FORECAST
# ============================================================

print("\nGenerating recursive 7-day forecast...")

history_prices = (
    calendar_prices.to_numpy(dtype=float).tolist()
)

history_dates = (
    calendar_prices.index.tolist()
)

# Keep historical observed data for seasonal calculations.
forecast_history = observed.copy()

forecast_rows = []

for _ in range(FORECAST_DAYS):

    target_date = (
        pd.Timestamp(history_dates[-1])
        + pd.Timedelta(days=1)
    )

    features = calculate_features(
        history_prices,
        history_dates,
        target_date,
        forecast_history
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

    predicted_price = max(0.0, predicted_price)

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

    forecast_history.loc[target_date] = predicted_price

forecast_df = pd.DataFrame(forecast_rows)

forecast_df.to_csv(
    OUTPUT_DIR / "svr_experiment_5_forecast_7_days.csv",
    index=False
)

print("\n7-day forecast:")
print(forecast_df.to_string(index=False))


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "experiment": 5,
    "model_name": "Seasonal Percentage-Change RBF SVR",
    "dataset": str(DATA_PATH),
    "market": "Sambhal",
    "commodity": "Onion",
    "kernel": "rbf",

    "target": (
        "(current_price - previous_calendar_day_price) "
        "/ previous_calendar_day_price"
    ),

    "alignment": {
        "usable_samples": len(X_all),
        "training_rows": len(X_train_all),
        "test_rows": len(X_test_all),
        "test_start": str(test_dates[0].date())
    },

    "baseline": {
        "features": BASELINE_FEATURES,
        "parameters": baseline_params,
        "test_metrics": baseline_metrics
    },

    "selected_experiment_5": {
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

    "improvement_vs_baseline_percent": float(
        improvement_vs_baseline
    ),

    "improvement_vs_persistence_percent": float(
        improvement_vs_persistence
    ),

    "forecast_days": FORECAST_DAYS,
    "latest_observation_date": str(
        df["date"].max().date()
    )
}

with open(
    OUTPUT_DIR / "svr_experiment_5_config.json",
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
print("EXPERIMENT 5 COMPLETE")
print("=" * 70)

print("Selected feature set:", best_result["feature_set"])
print("Selected feature count:", len(selected_features))
print("Selected parameters:", selected_params)

print(
    f"Original baseline MAE: Rs {baseline_metrics['MAE']:.2f}"
)

print(
    f"Experiment 5 MAE: Rs {selected_metrics['MAE']:.2f}"
)

print(
    f"Improvement over baseline: "
    f"{improvement_vs_baseline:.2f}%"
)

if selected_metrics["MAE"] < baseline_metrics["MAE"]:

    print("\nFINAL DECISION: Experiment 5 beats the baseline.")

else:

    print("\nFINAL DECISION: RETAIN THE ORIGINAL BASELINE SVR.")

print(f"\nOutput folder: {OUTPUT_DIR}")

print("- svr_experiment_5_all_cv_results.csv")
print("- svr_experiment_5_feature_comparison.csv")
print("- svr_experiment_5_test_predictions.csv")
print("- svr_experiment_5_model.joblib")
print("- svr_experiment_5_forecast_7_days.csv")
print("- svr_experiment_5_config.json")
