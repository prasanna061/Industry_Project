import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "research" / "sambhal_onion_daily.csv"
OUTPUT_DIR = BASE_DIR / "models" / "updated" / "svr_experiment_1_price_mae"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SIZE = 0.20
N_SPLITS = 5
FORECAST_DAYS = 7

FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14",
    "mean_3", "mean_7", "mean_14", "std_7", "std_14",
    "change_1", "change_3", "change_7", "return_1", "return_3",
    "momentum_1", "acceleration_1", "direction_balance_7",
    "trend_7", "trend_14", "day_of_week", "month",
    "day_of_year_sin", "day_of_year_cos"
]

# 245 combinations. The existing baseline uses 150.
PARAM_GRID = {
    "regressor__svr__C": [0.1, 1, 10, 50, 100, 300, 500],
    "regressor__svr__epsilon": [0.03, 0.05, 0.1, 0.2, 0.3],
    "regressor__svr__gamma": [
        "scale", 0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01
    ]
}


def calculate_features(history_prices, history_dates, target_date):
    p = np.asarray(history_prices, dtype=float)
    target_date = pd.Timestamp(target_date)

    if len(p) < 31:
        raise ValueError("At least 31 calendar days of history are required.")

    f = {}
    for lag in [1, 2, 3, 7, 14]:
        f[f"lag_{lag}"] = p[-lag]

    for window in [3, 7, 14]:
        recent = p[-window:]
        f[f"mean_{window}"] = np.mean(recent)
        if window in [7, 14]:
            f[f"std_{window}"] = np.std(recent)

    for period in [1, 3, 7]:
        previous = p[-period - 1]
        change = p[-1] - previous
        f[f"change_{period}"] = change
        if period in [1, 3]:
            f[f"return_{period}"] = change / previous if previous else 0

    change_1 = p[-1] - p[-2]
    change_2 = p[-2] - p[-3]
    f["momentum_1"] = change_1
    f["acceleration_1"] = change_1 - change_2

    recent_changes = np.diff(p[-8:])
    f["direction_balance_7"] = int(
        np.sum(recent_changes > 0) - np.sum(recent_changes < 0)
    )

    for window in [7, 14]:
        recent = p[-window:]
        f[f"trend_{window}"] = (recent[-1] - recent[0]) / (window - 1)

    f["day_of_week"] = target_date.dayofweek
    f["month"] = target_date.month
    day = target_date.dayofyear
    f["day_of_year_sin"] = np.sin(2 * np.pi * day / 365.25)
    f["day_of_year_cos"] = np.cos(2 * np.pi * day / 365.25)
    return f


def create_dataset(df):
    observed = df.set_index("date")["modal_price"].sort_index()
    calendar = pd.date_range(observed.index.min(), observed.index.max(), freq="D")
    calendar_prices = observed.reindex(calendar).ffill()
    is_observed = pd.Series(calendar.isin(observed.index), index=calendar)

    prices = calendar_prices.to_numpy(dtype=float)
    rows, targets, target_dates, previous_prices = [], [], [], []

    for i in range(31, len(calendar)):
        # No synthetic target rows: both adjacent dates must be observed.
        if not (is_observed.iloc[i] and is_observed.iloc[i - 1]):
            continue

        previous_price = prices[i - 1]
        if previous_price <= 0:
            continue

        rows.append(calculate_features(prices[:i], calendar[:i], calendar[i]))
        targets.append((prices[i] - previous_price) / previous_price)
        target_dates.append(calendar[i])
        previous_prices.append(previous_price)

    X = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0)
    if X.empty:
        raise ValueError("No usable consecutive-day samples were created.")

    return (
        X[FEATURES],
        np.asarray(targets, dtype=float),
        pd.to_datetime(target_dates),
        np.asarray(previous_prices, dtype=float),
        calendar_prices
    )


def build_model():
    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("svr", SVR(kernel="rbf"))
    ])
    return TransformedTargetRegressor(
        regressor=pipe,
        transformer=RobustScaler()
    )


def metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(
            np.mean(
                np.abs((actual - predicted) / np.maximum(np.abs(actual), 1))
            ) * 100
        )
    }


def price_level_cv_search(X_train, y_train, previous_train):
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)
    combinations = list(ParameterGrid(PARAM_GRID))
    results = []

    total = len(combinations) * N_SPLITS
    completed = 0
    print(f"\nTesting {len(combinations)} parameter combinations ({total} fits).")
    print("CV objective: reconstructed price-level MAE in Rs/quintal.")

    for number, params in enumerate(combinations, start=1):
        fold_maes = []

        for train_idx, valid_idx in splitter.split(X_train):
            model = build_model()
            model.set_params(**params)
            model.fit(X_train.iloc[train_idx], y_train[train_idx])

            predicted_change = model.predict(X_train.iloc[valid_idx])
            previous = previous_train[valid_idx]
            actual_price = previous * (1 + y_train[valid_idx])
            predicted_price = previous * (1 + predicted_change)

            fold_maes.append(mean_absolute_error(actual_price, predicted_price))
            completed += 1

        results.append({
            **params,
            "mean_price_level_mae": float(np.mean(fold_maes)),
            "std_price_level_mae": float(np.std(fold_maes)),
            "fold_maes": str([round(x, 4) for x in fold_maes])
        })

        if number % 25 == 0 or number == len(combinations):
            print(f"Completed {number}/{len(combinations)} combinations "
                  f"({completed}/{total} fits)")

    results_df = pd.DataFrame(results).sort_values(
        ["mean_price_level_mae", "std_price_level_mae"]
    ).reset_index(drop=True)

    best = results_df.iloc[0]
    best_params = {
        "regressor__svr__C": best["regressor__svr__C"],
        "regressor__svr__epsilon": best["regressor__svr__epsilon"],
        "regressor__svr__gamma": best["regressor__svr__gamma"]
    }
    return best_params, results_df


def main():
    print("=" * 70)
    print("EXPERIMENT 1: PRICE-LEVEL MAE OPTIMIZED RBF SVR")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    required = {"market", "commodity", "date", "modal_price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["market"] = df["market"].astype(str).str.strip()
    df["commodity"] = df["commodity"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")

    df = df[
        (df["market"].str.casefold() == "sambhal") &
        (df["commodity"].str.casefold() == "onion")
    ].dropna(subset=["date", "modal_price"]).copy()

    df = df[df["modal_price"] > 0].sort_values("date").reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid Sambhal Onion records found.")
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates found; expected one daily row per date.")
    if len(df) < 100:
        raise ValueError("Not enough observations.")

    print(f"Dataset: {DATA_PATH}")
    print(f"Rows: {len(df)}")
    print(f"Date range: {df.date.min().date()} to {df.date.max().date()}")
    print(f"Gaps > 1 day: {int((df.date.diff().dt.days > 1).sum())}")

    X, y, dates, previous, calendar_prices = create_dataset(df)
    split = int(len(X) * (1 - TEST_SIZE))

    X_train, X_test = X.iloc[:split].copy(), X.iloc[split:].copy()
    y_train, y_test = y[:split], y[split:]
    previous_train = previous[:split]
    test_dates = dates[split:]
    test_previous = previous[split:]
    actual_test_prices = test_previous * (1 + y_test)

    print(f"\nFeatures: {len(FEATURES)}")
    print(f"Usable samples: {len(X)}")
    print(f"Training rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")
    print(f"Training ends: {dates[split - 1].date()}")
    print(f"Test begins: {test_dates[0].date()}")

    best_params, cv_results = price_level_cv_search(
        X_train, y_train, previous_train
    )
    cv_results.to_csv(OUTPUT_DIR / "svr_experiment_1_cv_results.csv", index=False)

    print("\nBest parameters:")
    print(best_params)
    print("Best mean CV price-level MAE: Rs "
          f"{cv_results.iloc[0]['mean_price_level_mae']:.2f}")

    # Evaluate once on the untouched chronological test partition.
    test_model = build_model()
    test_model.set_params(**best_params)
    test_model.fit(X_train, y_train)

    predicted_change = test_model.predict(X_test)
    predicted_prices = test_previous * (1 + predicted_change)
    svr_metrics = metrics(actual_test_prices, predicted_prices)

    persistence = test_previous.copy()
    persistence_metrics = metrics(actual_test_prices, persistence)
    improvement = (
        (persistence_metrics["MAE"] - svr_metrics["MAE"]) /
        persistence_metrics["MAE"] * 100
        if persistence_metrics["MAE"] else 0.0
    )

    print("\n" + "=" * 70)
    print("HELD-OUT TEST RESULTS")
    print("=" * 70)
    print("Price-level optimized RBF SVR:")
    print(f"MAE:  Rs {svr_metrics['MAE']:.2f}/quintal")
    print(f"RMSE: Rs {svr_metrics['RMSE']:.2f}/quintal")
    print(f"MAPE: {svr_metrics['MAPE']:.2f}%")
    print("\nPersistence baseline:")
    print(f"MAE:  Rs {persistence_metrics['MAE']:.2f}/quintal")
    print(f"RMSE: Rs {persistence_metrics['RMSE']:.2f}/quintal")
    print(f"MAPE: {persistence_metrics['MAPE']:.2f}%")
    print(f"\nImprovement vs persistence: {improvement:.2f}%")
    print("Previous baseline SVR MAE: Rs 66.35/quintal")
    print("Target: below Rs 60.00/quintal")

    test_output = pd.DataFrame({
        "date": test_dates,
        "actual_modal_price": actual_test_prices,
        "previous_actual_price": test_previous,
        "actual_percentage_change": y_test,
        "predicted_percentage_change": predicted_change,
        "svr_prediction": predicted_prices,
        "persistence_prediction": persistence,
        "svr_absolute_error": np.abs(actual_test_prices - predicted_prices),
        "persistence_absolute_error": np.abs(actual_test_prices - persistence)
    })
    test_output.to_csv(
        OUTPUT_DIR / "svr_experiment_1_test_predictions.csv", index=False
    )

    # Refit selected configuration on all usable samples for the saved model.
    final_model = build_model()
    final_model.set_params(**best_params)
    final_model.fit(X, y)
    joblib.dump(final_model, OUTPUT_DIR / "svr_experiment_1_model.joblib")

    # Recursive 7-calendar-day forecast, following baseline methodology.
    history_prices = calendar_prices.to_numpy(dtype=float).tolist()
    history_dates = calendar_prices.index.tolist()
    forecast_rows = []

    for _ in range(FORECAST_DAYS):
        target_date = pd.Timestamp(history_dates[-1]) + pd.Timedelta(days=1)
        feature_values = calculate_features(
            history_prices, history_dates, target_date
        )
        row = pd.DataFrame([feature_values], columns=FEATURES)
        row = row.replace([np.inf, -np.inf], np.nan).fillna(0)

        predicted_pct = float(final_model.predict(row)[0])
        previous_price = history_prices[-1]
        predicted_price = max(0.0, previous_price * (1 + predicted_pct))

        forecast_rows.append({
            "date": target_date.date().isoformat(),
            "previous_price": round(previous_price, 2),
            "predicted_percentage_change": round(predicted_pct, 6),
            "predicted_modal_price": round(predicted_price, 2)
        })
        history_prices.append(predicted_price)
        history_dates.append(target_date)

    forecast = pd.DataFrame(forecast_rows)
    forecast.to_csv(
        OUTPUT_DIR / "svr_experiment_1_forecast_7_days.csv", index=False
    )

    config = {
        "experiment": "Price-level MAE optimized percentage-change RBF SVR",
        "dataset": str(DATA_PATH),
        "market": "Sambhal",
        "commodity": "Onion",
        "kernel": "rbf",
        "features": FEATURES,
        "target": "One-calendar-day percentage price change",
        "training_rule": (
            "Only target rows with actual observations on both the target "
            "date and previous calendar date are used. Missing dates are "
            "forward-filled for historical features only."
        ),
        "test_size": TEST_SIZE,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "usable_samples": len(X),
        "training_date_end": str(dates[split - 1].date()),
        "test_date_start": str(test_dates[0].date()),
        "best_parameters": best_params,
        "cv_objective": "Reconstructed price-level MAE (Rs/quintal)",
        "best_mean_cv_price_level_mae": float(
            cv_results.iloc[0]["mean_price_level_mae"]
        ),
        "test_metrics": svr_metrics,
        "persistence_metrics": persistence_metrics,
        "mae_improvement_vs_persistence_percent": float(improvement),
        "forecast_days": FORECAST_DAYS,
        "latest_observation_date": str(df["date"].max().date())
    }
    with open(
        OUTPUT_DIR / "svr_experiment_1_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=4, default=str)

    print("\n7-day forecast:")
    print(forecast.to_string(index=False))
    print("\nExperiment 1 complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Files saved:")
    print("- svr_experiment_1_model.joblib")
    print("- svr_experiment_1_config.json")
    print("- svr_experiment_1_cv_results.csv")
    print("- svr_experiment_1_test_predictions.csv")
    print("- svr_experiment_1_forecast_7_days.csv")


if __name__ == "__main__":
    main()
