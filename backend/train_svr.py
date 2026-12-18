
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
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

OUTPUT_DIR = BASE_DIR / "models" / "svr_weighted"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
N_SPLITS = 5
FORECAST_DAYS = 7

# Higher strengths give more importance to difficult examples.
WEIGHT_STRENGTHS = [0.0, 0.5, 1.0, 1.5, 2.0]

# Prevent a small number of difficult examples dominating training.
MAX_SAMPLE_WEIGHT = 4.0
MAX_ERROR_MULTIPLIER = 3.0


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def calculate_features(history, history_dates, target_date):
    """
    Uses only observations before target_date.
    """

    prices = np.asarray(history, dtype=float)
    dates = pd.to_datetime(history_dates)

    if len(prices) < 31:
        raise ValueError(
            "At least 31 historical observations are required."
        )

    target_date = pd.Timestamp(target_date)

    features = {}

    # --------------------------------------------------------
    # Price lags
    # --------------------------------------------------------

    for lag in [1, 2, 3, 4, 5, 7, 10, 14, 21, 30]:
        features[f"lag_{lag}"] = prices[-lag]

    # --------------------------------------------------------
    # Rolling statistics
    # --------------------------------------------------------

    for window in [3, 5, 7, 14, 21, 30]:

        recent = prices[-window:]

        features[f"mean_{window}"] = np.mean(recent)
        features[f"median_{window}"] = np.median(recent)
        features[f"std_{window}"] = np.std(recent)
        features[f"range_{window}"] = (
            np.max(recent) - np.min(recent)
        )

    # --------------------------------------------------------
    # Price changes and returns
    # --------------------------------------------------------

    for period in [1, 2, 3, 5, 7, 14]:

        previous = prices[-period - 1]
        change = prices[-1] - previous

        features[f"change_{period}"] = change

        features[f"return_{period}"] = (
            change / previous if previous != 0 else 0
        )

    # --------------------------------------------------------
    # Momentum and acceleration
    # --------------------------------------------------------

    change_1 = prices[-1] - prices[-2]
    change_2 = prices[-2] - prices[-3]
    change_3 = prices[-3] - prices[-4]

    features["momentum_1"] = change_1
    features["momentum_2"] = change_2
    features["momentum_3"] = change_3

    features["acceleration_1"] = change_1 - change_2
    features["acceleration_2"] = change_2 - change_3

    features["momentum_change"] = change_1 - change_3

    # --------------------------------------------------------
    # Direction of recent movements
    # --------------------------------------------------------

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

    # Consecutive movement in the same direction.
    last_direction = np.sign(change_1)
    consecutive_direction = 0

    for change in recent_changes[::-1]:

        if np.sign(change) == last_direction and last_direction != 0:
            consecutive_direction += 1
        else:
            break

    features["consecutive_direction"] = consecutive_direction

    # --------------------------------------------------------
    # Trend features
    # --------------------------------------------------------

    for window in [3, 7, 14, 30]:

        recent = prices[-window:]

        features[f"trend_{window}"] = (
            (recent[-1] - recent[0]) / (window - 1)
        )

    # --------------------------------------------------------
    # Price relative to rolling averages
    # --------------------------------------------------------

    for window in [7, 14, 30]:

        recent = prices[-window:]

        average = np.mean(recent)
        median = np.median(recent)

        features[f"price_vs_mean_{window}"] = (
            prices[-1] - average
        )

        features[f"price_vs_median_{window}"] = (
            prices[-1] - median
        )

    # --------------------------------------------------------
    # Volatility
    # --------------------------------------------------------

    for window in [7, 14, 30]:

        recent_changes = np.diff(prices[-window:])

        features[f"volatility_{window}"] = (
            np.std(recent_changes)
        )

        features[f"absolute_volatility_{window}"] = (
            np.mean(np.abs(recent_changes))
        )

    # --------------------------------------------------------
    # Recent shock indicators
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Calendar features
    # --------------------------------------------------------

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
# CREATE SUPERVISED DATASET
# ============================================================

def create_dataset(df):

    prices = df["modal_price"].to_numpy(dtype=float)
    dates = pd.to_datetime(df["report_date"]).to_numpy()

    rows = []
    targets = []
    target_dates = []
    previous_prices = []
    rolling_prices = []

    for i in range(31, len(df)):

        history = prices[:i]
        history_dates = dates[:i]

        target_date = pd.Timestamp(dates[i])

        features = calculate_features(
            history,
            history_dates,
            target_date
        )

        # Predict the change from the previous observed price.
        target_change = prices[i] - prices[i - 1]

        rows.append(features)
        targets.append(target_change)
        target_dates.append(target_date)

        previous_prices.append(prices[i - 1])

        # Seven previous actual observations.
        rolling_prices.append(
            np.mean(prices[i - 7:i])
        )

    X = pd.DataFrame(rows)

    X = X.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return (
        X,
        np.asarray(targets, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float),
        np.asarray(rolling_prices, dtype=float)
    )


# ============================================================
# MODEL
# ============================================================

def build_svr():

    pipeline = Pipeline([
        ("scaler", RobustScaler()),
        ("svr", SVR(kernel="rbf"))
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        transformer=RobustScaler()
    )


PARAM_GRID = {
    "regressor__svr__C": [10, 50, 100, 300],
    "regressor__svr__epsilon": [0.05, 0.1, 0.2],
    "regressor__svr__gamma": ["scale", 0.001, 0.01]
}


def tune_unweighted_model(X, y):

    print("\nTuning original unweighted SVR...")

    search = GridSearchCV(
        estimator=build_svr(),
        param_grid=PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=N_SPLITS),
        n_jobs=-1,
        verbose=0
    )

    search.fit(X, y)

    print(
        "Unweighted best CV MAE: "
        f"Rs {-search.best_score_:.2f}"
    )

    print("Best parameters:", search.best_params_)

    return search.best_estimator_


# ============================================================
# OUT-OF-FOLD PREDICTIONS
# ============================================================

def generate_oof_predictions(model, X, y, label):

    splitter = TimeSeriesSplit(n_splits=N_SPLITS)

    predictions = np.full(
        len(X),
        np.nan,
        dtype=float
    )

    print(f"\nGenerating OOF predictions: {label}")

    for fold, (fit_idx, validation_idx) in enumerate(
        splitter.split(X),
        start=1
    ):

        fold_model = clone(model)

        fold_model.fit(
            X.iloc[fit_idx],
            y[fit_idx]
        )

        predictions[validation_idx] = (
            fold_model.predict(
                X.iloc[validation_idx]
            )
        )

        print(f"Completed fold {fold}/{N_SPLITS}")

    return predictions


# ============================================================
# ADAPTIVE SAMPLE WEIGHTS
# ============================================================

def calculate_sample_weights(y, oof_predictions, strength):

    """
    A sample receives extra weight when an earlier-trained
    model made a large OOF error on that sample.

    Samples without OOF predictions receive weight 1.
    """

    weights = np.ones(
        len(y),
        dtype=float
    )

    valid = np.isfinite(oof_predictions)

    if not np.any(valid) or strength == 0:
        return weights

    errors = np.abs(
        y[valid] - oof_predictions[valid]
    )

    error_scale = np.median(errors)

    if error_scale <= 0:
        error_scale = np.mean(errors) + 1e-8

    normalized_errors = errors / (error_scale + 1e-8)

    normalized_errors = np.clip(
        normalized_errors,
        0,
        MAX_ERROR_MULTIPLIER
    )

    weights[valid] = (
        1 + strength * normalized_errors
    )

    weights = np.clip(
        weights,
        1,
        MAX_SAMPLE_WEIGHT
    )

    return weights


# ============================================================
# WEIGHTED MODEL TUNING
# ============================================================

def tune_weighted_model(X, y, sample_weights, strength):

    print(
        f"\nTuning weighted SVR "
        f"(weight strength={strength})..."
    )

    search = GridSearchCV(
        estimator=build_svr(),
        param_grid=PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=N_SPLITS),
        n_jobs=-1,
        verbose=0
    )

    search.fit(
        X,
        y,
        svr__sample_weight=sample_weights
    )

    print(
        f"Strength {strength} CV MAE: "
        f"Rs {-search.best_score_:.2f}"
    )

    return search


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


def print_metrics(name, actual, predicted):

    metrics = calculate_metrics(actual, predicted)

    print(f"\n{name}")
    print(f"MAE:  Rs {metrics['MAE']:.2f}/quintal")
    print(f"RMSE: Rs {metrics['RMSE']:.2f}/quintal")
    print(f"MAPE: {metrics['MAPE']:.2f}%")

    return metrics


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("ADAPTIVE SAMPLE-WEIGHTED SVR")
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
# DATASET
# ============================================================

X, y, target_dates, previous_prices, rolling_prices = (
    create_dataset(df)
)

print(f"\nFeature rows: {len(X)}")
print(f"Feature count: {X.shape[1]}")


# ============================================================
# CHRONOLOGICAL 80/20 SPLIT
# ============================================================

split_index = int(len(X) * (1 - TEST_SIZE))

X_train = X.iloc[:split_index].copy()
X_test = X.iloc[split_index:].copy()

y_train = y[:split_index]
y_test = y[split_index:]

train_dates = target_dates[:split_index]
test_dates = target_dates[split_index:]

test_previous_prices = previous_prices[split_index:]
test_rolling_prices = rolling_prices[split_index:]

actual_test_prices = test_previous_prices + y_test

print("\nChronological split")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"Training ends: {train_dates[-1].date()}")
print(f"Testing starts: {test_dates[0].date()}")


# ============================================================
# STEP 1: TUNE UNWEIGHTED MODEL
# ============================================================

unweighted_model = tune_unweighted_model(
    X_train,
    y_train
)


# ============================================================
# STEP 2: GENERATE TRAINING-ONLY OOF ERRORS
# ============================================================

unweighted_oof = generate_oof_predictions(
    unweighted_model,
    X_train,
    y_train,
    "unweighted training data"
)

valid_oof = np.isfinite(unweighted_oof)

print(
    "\nAvailable OOF examples: "
    f"{int(valid_oof.sum())}"
)

print(
    "Unweighted OOF MAE: Rs "
    f"{mean_absolute_error(y_train[valid_oof], unweighted_oof[valid_oof]):.2f}"
)


# ============================================================
# STEP 3: TUNE SAMPLE-WEIGHTING STRENGTH
# ============================================================

print("\n" + "=" * 65)
print("ADAPTIVE SAMPLE-WEIGHTING EXPERIMENT")
print("=" * 65)

weighting_results = []

best_weighted_search = None
best_weighted_strength = None
best_weighted_cv_mae = float("inf")

for strength in WEIGHT_STRENGTHS:

    sample_weights = calculate_sample_weights(
        y_train,
        unweighted_oof,
        strength
    )

    print(
        f"\nWeight strength: {strength}"
        f"\nAverage sample weight: {np.mean(sample_weights):.3f}"
        f"\nMaximum sample weight: {np.max(sample_weights):.3f}"
    )

    search = tune_weighted_model(
        X_train,
        y_train,
        sample_weights,
        strength
    )

    cv_mae = -search.best_score_

    weighting_results.append({
        "strength": strength,
        "cv_mae": float(cv_mae),
        "best_params": search.best_params_,
        "average_weight": float(np.mean(sample_weights)),
        "maximum_weight": float(np.max(sample_weights))
    })

    if cv_mae < best_weighted_cv_mae:

        best_weighted_cv_mae = cv_mae
        best_weighted_search = search
        best_weighted_strength = strength


print("\nSelected weighting strength:", best_weighted_strength)
print(
    "Selected weighted CV MAE: "
    f"Rs {best_weighted_cv_mae:.2f}"
)


# ============================================================
# STEP 4: EVALUATE ON UNTOUCHED TEST DATA
# ============================================================

print("\n" + "=" * 65)
print("EVALUATING UNTOUCHED TEST DATA")
print("=" * 65)

# The unweighted model is refitted on all training data.
unweighted_model.fit(
    X_train,
    y_train
)

unweighted_test_changes = unweighted_model.predict(X_test)

unweighted_test_prices = (
    test_previous_prices + unweighted_test_changes
)

# Weighted model was selected using training-only CV.
weighted_model = best_weighted_search.best_estimator_

weighted_test_changes = weighted_model.predict(X_test)

weighted_test_prices = (
    test_previous_prices + weighted_test_changes
)

persistence_predictions = test_previous_prices.copy()

rolling_predictions = test_rolling_prices.copy()

unweighted_metrics = print_metrics(
    "Unweighted SVR",
    actual_test_prices,
    unweighted_test_prices
)

weighted_metrics = print_metrics(
    "Adaptive Sample-Weighted SVR",
    actual_test_prices,
    weighted_test_prices
)

persistence_metrics = print_metrics(
    "Persistence",
    actual_test_prices,
    persistence_predictions
)

rolling_metrics = print_metrics(
    "7-observation Rolling Average",
    actual_test_prices,
    rolling_predictions
)


# ============================================================
# STEP 5: COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

best_baseline_mae = min(
    persistence_metrics["MAE"],
    rolling_metrics["MAE"]
)

best_baseline_name = (
    "Persistence"
    if persistence_metrics["MAE"] <= rolling_metrics["MAE"]
    else "Rolling Average"
)

print(f"\nBest baseline: {best_baseline_name}")
print(f"Best baseline MAE: Rs {best_baseline_mae:.2f}")

print(f"Unweighted SVR MAE: Rs {unweighted_metrics['MAE']:.2f}")
print(f"Weighted SVR MAE: Rs {weighted_metrics['MAE']:.2f}")

weighted_improvement = (
    (
        unweighted_metrics["MAE"] -
        weighted_metrics["MAE"]
    ) / unweighted_metrics["MAE"]
) * 100

print(
    f"\nWeighted model improvement over unweighted: "
    f"{weighted_improvement:.2f}%"
)

if weighted_metrics["MAE"] < unweighted_metrics["MAE"]:
    print("Sample weighting improved test MAE.")
else:
    print("Sample weighting did not improve test MAE.")

if weighted_metrics["MAE"] < best_baseline_mae:
    print("Weighted SVR beats the best baseline.")
else:
    print("Weighted SVR does not beat the best baseline.")

print("\nTarget MAE: Rs 50.00")

if weighted_metrics["MAE"] <= 50:
    print("Target reached!")
else:
    print("Target not reached. All test observations were retained.")


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_results = pd.DataFrame({
    "report_date": test_dates,
    "actual_modal_price": actual_test_prices,
    "previous_actual_price": test_previous_prices,
    "unweighted_svr_prediction": unweighted_test_prices,
    "weighted_svr_prediction": weighted_test_prices,
    "persistence_prediction": persistence_predictions,
    "rolling_average_prediction": rolling_predictions,
    "unweighted_absolute_error": np.abs(
        actual_test_prices - unweighted_test_prices
    ),
    "weighted_absolute_error": np.abs(
        actual_test_prices - weighted_test_prices
    ),
    "actual_price_change": y_test,
    "unweighted_predicted_change": unweighted_test_changes,
    "weighted_predicted_change": weighted_test_changes
})

test_results.to_csv(
    OUTPUT_DIR / "svr_weighted_test_predictions.csv",
    index=False
)


# ============================================================
# SAVE WEIGHTING EXPERIMENT RESULTS
# ============================================================

with open(
    OUTPUT_DIR / "svr_weighting_experiments.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        weighting_results,
        file,
        indent=4,
        default=str
    )


# ============================================================
# STEP 6: GENERATE FULL-DATA OOF WEIGHTS FOR FINAL MODEL
# ============================================================

print("\nGenerating full-data OOF predictions for final training...")

full_oof_predictions = generate_oof_predictions(
    unweighted_model,
    X,
    y,
    "full dataset"
)

full_weights = calculate_sample_weights(
    y,
    full_oof_predictions,
    best_weighted_strength
)

print(
    "\nFinal training average sample weight: "
    f"{np.mean(full_weights):.3f}"
)


# ============================================================
# STEP 7: TRAIN FINAL WEIGHTED MODEL ON ALL DATA
# ============================================================

print("\nTraining final weighted model on all observations...")

final_model = clone(best_weighted_search.best_estimator_)

final_model.fit(
    X,
    y,
    svr__sample_weight=full_weights
)


# ============================================================
# STEP 8: GENERATE 7-DAY FORECAST
# ============================================================

print("\nGenerating 7-day forecast...")

forecast_history = df["modal_price"].to_list()
forecast_dates = df["report_date"].to_list()

forecast_rows = []

last_date = pd.Timestamp(forecast_dates[-1])

for day in range(1, FORECAST_DAYS + 1):

    next_date = last_date + pd.Timedelta(days=day)

    features = calculate_features(
        forecast_history,
        forecast_dates,
        next_date
    )

    X_next = pd.DataFrame([features])

    X_next = X_next.reindex(
        columns=X.columns,
        fill_value=0
    )

    predicted_change = float(
        final_model.predict(X_next)[0]
    )

    previous_price = forecast_history[-1]

    predicted_price = max(
        0,
        previous_price + predicted_change
    )

    forecast_rows.append({
        "report_date": next_date.date(),
        "previous_price": previous_price,
        "predicted_change": predicted_change,
        "predicted_modal_price": predicted_price
    })

    forecast_history.append(predicted_price)
    forecast_dates.append(next_date)


forecast_df = pd.DataFrame(forecast_rows)

forecast_df.to_csv(
    OUTPUT_DIR / "svr_weighted_forecast_7_days.csv",
    index=False
)

print("\n7-DAY FORECAST")
print(forecast_df.to_string(index=False))


# ============================================================
# SAVE MODELS AND CONFIGURATION
# ============================================================

joblib.dump(
    unweighted_model,
    OUTPUT_DIR / "svr_unweighted_model.joblib"
)

joblib.dump(
    final_model,
    OUTPUT_DIR / "svr_weighted_model.joblib"
)

config = {
    "model_type": "Adaptive Sample-Weighted SVR",
    "commodity": "Onion",
    "state": "Uttar Pradesh",
    "district": "Sambhal",
    "test_size": TEST_SIZE,
    "training_observations": int(len(X_train)),
    "test_observations": int(len(X_test)),
    "feature_count": int(X.shape[1]),
    "features": list(X.columns),
    "selected_weight_strength": float(best_weighted_strength),
    "maximum_sample_weight": MAX_SAMPLE_WEIGHT,
    "weighting_experiments": weighting_results,
    "unweighted_test_metrics": unweighted_metrics,
    "weighted_test_metrics": weighted_metrics,
    "persistence_metrics": persistence_metrics,
    "rolling_average_metrics": rolling_metrics,
    "weighted_improvement_percent": float(weighted_improvement),
    "forecast_days": FORECAST_DAYS
}

with open(
    OUTPUT_DIR / "svr_weighted_config.json",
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
print("ADAPTIVE WEIGHTED SVR TRAINING COMPLETE")
print("=" * 65)

print(f"\nSaved files in: {OUTPUT_DIR}")

print("- svr_unweighted_model.joblib")
print("- svr_weighted_model.joblib")
print("- svr_weighted_config.json")
print("- svr_weighting_experiments.json")
print("- svr_weighted_test_predictions.csv")
print("- svr_weighted_forecast_7_days.csv")
