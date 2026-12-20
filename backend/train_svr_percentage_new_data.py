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

# New prepared daily dataset. It already contains Sambhal + Onion rows.
DATA_PATH = BASE_DIR / "data" / "research" / "sambhal_onion_daily.csv"

OUTPUT_DIR = BASE_DIR / "models" / "updated" / "svr_percentage"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
N_SPLITS = 5
FORECAST_DAYS = 7


# ============================================================
# COMPACT FEATURES - SAME 24 FEATURES AS THE EXISTING MODEL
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


# ============================================================
# FEATURE ENGINEERING
# `history_prices` represents consecutive CALENDAR days.
# Missing market dates are forward-filled for feature history only.
# ============================================================

def calculate_features(history_prices, history_dates, target_date):

    prices = np.asarray(history_prices, dtype=float)
    dates = pd.to_datetime(history_dates)
    target_date = pd.Timestamp(target_date)

    if len(prices) < 31:
        raise ValueError("At least 31 calendar days of history are required.")

    features = {}

    for lag in [1, 2, 3, 4, 5, 7, 10, 14, 21, 30]:
        features[f"lag_{lag}"] = prices[-lag]

    for window in [3, 5, 7, 14, 21, 30]:
        recent = prices[-window:]
        features[f"mean_{window}"] = np.mean(recent)
        features[f"median_{window}"] = np.median(recent)
        features[f"std_{window}"] = np.std(recent)
        features[f"range_{window}"] = np.max(recent) - np.min(recent)

    for period in [1, 2, 3, 5, 7, 14]:
        previous = prices[-period - 1]
        change = prices[-1] - previous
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

    features["positive_days_7"] = int(np.sum(recent_changes > 0))
    features["negative_days_7"] = int(np.sum(recent_changes < 0))
    features["zero_change_days_7"] = int(np.sum(recent_changes == 0))

    features["direction_balance_7"] = (
        features["positive_days_7"] - features["negative_days_7"]
    )

    last_direction = np.sign(change_1)
    consecutive_direction = 0

    for change in recent_changes[::-1]:
        if np.sign(change) == last_direction and last_direction != 0:
            consecutive_direction += 1
        else:
            break

    features["consecutive_direction"] = consecutive_direction

    for window in [3, 7, 14, 30]:
        recent = prices[-window:]
        features[f"trend_{window}"] = (
            (recent[-1] - recent[0]) / (window - 1)
        )

    for window in [7, 14, 30]:
        recent = prices[-window:]
        features[f"price_vs_mean_{window}"] = (
            prices[-1] - np.mean(recent)
        )
        features[f"price_vs_median_{window}"] = (
            prices[-1] - np.median(recent)
        )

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
    features["largest_recent_change"] = np.max(np.abs(recent_changes))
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

    # Kept for compatibility with the original feature function.
    # This field is not part of COMPACT_FEATURES.
    features["days_since_last_observation"] = (
        target_date - dates[-1]
    ).days

    return features


# ============================================================
# CREATE CALENDAR-ALIGNED PERCENTAGE-CHANGE DATASET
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

    # Forward-fill is used only to construct calendar-based lag features.
    # We do NOT create synthetic target rows for missing market dates.
    calendar_prices = observed.reindex(calendar).ffill()
    is_observed = pd.Series(calendar.isin(observed.index), index=calendar)

    prices = calendar_prices.to_numpy(dtype=float)
    dates = calendar.to_numpy()

    rows = []
    percentage_changes = []
    target_dates = []
    previous_prices = []

    for i in range(31, len(calendar)):

        # Train only where both the target day and the previous calendar
        # day have actual market observations. This avoids treating a
        # multi-day reporting gap as a one-day price movement.
        if not (is_observed.iloc[i] and is_observed.iloc[i - 1]):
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
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    if X.empty:
        raise ValueError(
            "No usable consecutive-day training rows were created. "
            "Check the input dates and observations."
        )

    return (
        X,
        np.asarray(percentage_changes, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float),
        calendar_prices
    )


# ============================================================
# BUILD PERCENTAGE-CHANGE RBF SVR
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
    rmse = np.sqrt(mean_squared_error(actual, predicted))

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
# HYPERPARAMETER GRID - UNCHANGED FROM EXISTING SVR
# ============================================================

PARAM_GRID = {
    "regressor__svr__C": [1, 10, 50, 100, 300, 500],
    "regressor__svr__epsilon": [0.03, 0.05, 0.1, 0.2, 0.3],
    "regressor__svr__gamma": [
        "scale",
        0.0005,
        0.001,
        0.005,
        0.01
    ]
}


# ============================================================
# LOAD AND VALIDATE NEW DATA
# ============================================================

print("=" * 70)
print("PERCENTAGE-CHANGE RBF SVR TRAINING - NEW SAMBHAL DATA")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = {"market", "commodity", "date", "modal_price"}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Input dataset is missing required columns: {sorted(missing_columns)}"
    )

df["market"] = df["market"].astype(str).str.strip()
df["commodity"] = df["commodity"].astype(str).str.strip()
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")

df = df[
    (df["market"].str.casefold() == "sambhal") &
    (df["commodity"].str.casefold() == "onion")
].copy()

df = df.dropna(subset=["date", "modal_price"])
df = df[df["modal_price"] > 0]
df = df.sort_values("date").reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No valid Sambhal Onion rows found in the supplied dataset."
    )

if df["date"].duplicated().any():
    duplicates = int(df["date"].duplicated().sum())
    raise ValueError(
        f"Found {duplicates} duplicate Sambhal Onion dates. "
        "The prepared daily file is expected to have one row per date."
    )

if len(df) < 100:
    raise ValueError("Not enough observations to train the SVR model.")

print(f"\nDataset: {DATA_PATH}")
print(f"Market: {df['market'].iloc[0]}")
print(f"Commodity: {df['commodity'].iloc[0]}")
print(f"Observed rows: {len(df)}")
print(
    f"Date range: {df['date'].min().date()} "
    f"to {df['date'].max().date()}"
)

gap_days = df["date"].diff().dt.days
print(f"Calendar gaps greater than 1 day: {int((gap_days > 1).sum())}")


# ============================================================
# PREPARE DATA
# ============================================================

X, y, target_dates, previous_prices, calendar_prices = create_dataset(df)

missing_features = [
    feature for feature in COMPACT_FEATURES
    if feature not in X.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")

X = X[COMPACT_FEATURES]

if len(X) <= N_SPLITS + 10:
    raise ValueError(
        f"Not enough consecutive-day samples for {N_SPLITS}-fold "
        "time-series cross-validation."
    )

split_index = int(len(X) * (1 - TEST_SIZE))

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y[:split_index]
y_test = y[split_index:]

test_dates = target_dates[split_index:]
test_previous_prices = previous_prices[split_index:]

actual_test_prices = test_previous_prices * (1 + y_test)

print(f"\nFeatures: {len(COMPACT_FEATURES)}")
print(f"Usable consecutive-day samples: {len(X)}")
print(f"Training rows: {len(X_train)}")
print(f"Test rows: {len(X_test)}")
print(f"Test begins: {test_dates[0].date()}")


# ============================================================
# HYPERPARAMETER OPTIMIZATION
# ============================================================

print("\nStarting time-series cross-validation...")

search = GridSearchCV(
    estimator=build_model(),
    param_grid=PARAM_GRID,
    scoring="neg_mean_absolute_error",
    cv=TimeSeriesSplit(n_splits=N_SPLITS),
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)
best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)
print(
    "Best training CV MAE (percentage-change units): "
    f"{-search.best_score_:.6f}"
)


# ============================================================
# HELD-OUT TEST EVALUATION
# ============================================================

predicted_percentage_changes = best_model.predict(X_test)

predicted_test_prices = (
    test_previous_prices * (1 + predicted_percentage_changes)
)

actual_test_prices = test_previous_prices * (1 + y_test)

svr_metrics = calculate_metrics(
    actual_test_prices,
    predicted_test_prices
)

persistence_predictions = test_previous_prices.copy()

persistence_metrics = calculate_metrics(
    actual_test_prices,
    persistence_predictions
)

print("\n" + "=" * 70)
print("HELD-OUT TEST RESULTS")
print("=" * 70)

print("\nPercentage-change RBF SVR:")
print(f"MAE:  Rs {svr_metrics['MAE']:.2f}")
print(f"RMSE: Rs {svr_metrics['RMSE']:.2f}")
print(f"MAPE: {svr_metrics['MAPE']:.2f}%")

print("\nPersistence baseline:")
print(f"MAE:  Rs {persistence_metrics['MAE']:.2f}")
print(f"RMSE: Rs {persistence_metrics['RMSE']:.2f}")
print(f"MAPE: {persistence_metrics['MAPE']:.2f}%")

improvement = (
    (persistence_metrics["MAE"] - svr_metrics["MAE"]) /
    persistence_metrics["MAE"] * 100
    if persistence_metrics["MAE"] != 0 else 0.0
)

print(f"\nMAE improvement vs persistence: {improvement:.2f}%")


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_predictions = pd.DataFrame({
    "date": test_dates,
    "actual_modal_price": actual_test_prices,
    "previous_actual_price": test_previous_prices,
    "actual_percentage_change": y_test,
    "predicted_percentage_change": predicted_percentage_changes,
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
    OUTPUT_DIR / "svr_percentage_test_predictions.csv",
    index=False
)


# ============================================================
# TRAIN FINAL MODEL ON ALL USABLE OBSERVATIONS
# ============================================================

print("\nTraining final model on all usable observations...")

final_model = search.best_estimator_
final_model.fit(X, y)

joblib.dump(
    final_model,
    OUTPUT_DIR / "svr_percentage_model.joblib"
)


# ============================================================
# RECURSIVE 7-CALENDAR-DAY FORECAST
# ============================================================

print("\nGenerating recursive 7-calendar-day forecast...")

history_prices = calendar_prices.to_numpy(dtype=float).tolist()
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
        [features],
        columns=COMPACT_FEATURES
    )

    feature_row = feature_row.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    predicted_percentage_change = float(
        final_model.predict(feature_row)[0]
    )

    previous_price = history_prices[-1]

    predicted_price = (
        previous_price * (1 + predicted_percentage_change)
    )

    # A percentage-change forecast below -100% is not a valid price.
    predicted_price = max(0.0, predicted_price)

    forecast_rows.append({
        "date": target_date.date().isoformat(),
        "previous_price": round(previous_price, 2),
        "predicted_percentage_change": round(
            predicted_percentage_change, 6
        ),
        "predicted_modal_price": round(predicted_price, 2)
    })

    history_prices.append(predicted_price)
    history_dates.append(target_date)

forecast_df = pd.DataFrame(forecast_rows)

forecast_df.to_csv(
    OUTPUT_DIR / "svr_percentage_forecast_7_days.csv",
    index=False
)

print("\n7-day forecast:")
print(forecast_df.to_string(index=False))


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "model_name": "Percentage-Change RBF SVR",
    "dataset": str(DATA_PATH),
    "market": "Sambhal",
    "commodity": "Onion",
    "target": "(current_calendar_day_price - previous_calendar_day_price) / previous_calendar_day_price",
    "training_rule": (
        "Only target rows with actual observations on both the target "
        "date and previous calendar date are used. Missing dates are "
        "forward-filled for historical features only."
    ),
    "kernel": "rbf",
    "features": COMPACT_FEATURES,
    "test_size": TEST_SIZE,
    "training_rows": len(X_train),
    "test_rows": len(X_test),
    "usable_samples": len(X),
    "training_date_end": str(target_dates[split_index - 1].date()),
    "test_date_start": str(test_dates[0].date()),
    "best_parameters": search.best_params_,
    "training_cv_mae_percentage_units": float(-search.best_score_),
    "test_metrics": svr_metrics,
    "persistence_metrics": persistence_metrics,
    "mae_improvement_vs_persistence_percent": float(improvement),
    "forecast_days": FORECAST_DAYS,
    "latest_observation_date": str(df["date"].max().date())
}

with open(
    OUTPUT_DIR / "svr_percentage_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(config, file, indent=4, default=str)

print("\n" + "=" * 70)
print("PERCENTAGE-CHANGE RBF SVR TRAINING COMPLETE")
print("=" * 70)

print(f"\nOutput folder: {OUTPUT_DIR}")
print("- svr_percentage_model.joblib")
print("- svr_percentage_config.json")
print("- svr_percentage_test_predictions.csv")
print("- svr_percentage_forecast_7_days.csv")
