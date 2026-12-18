
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sambhal_onion_prices.csv"

SVR_DIR = BASE_DIR / "models" / "svr_percentage"
SVR_FORECAST_PATH = SVR_DIR / "svr_percentage_forecast_7_days.csv"
SVR_CONFIG_PATH = SVR_DIR / "svr_percentage_config.json"

SUPPORTED_COMMODITY = "Onion"
SUPPORTED_MARKET = "Sambhal"
SUPPORTED_STATE = "Uttar Pradesh"
PRICE_UNIT = "Rs/quintal"


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Mandi Price Intelligence API",
    description="Mandi price forecasting using Percentage-Change RBF SVR.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HISTORICAL DATA
# ============================================================

@lru_cache(maxsize=1)
def get_price_series():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "report_date",
        "modal_price",
        "state_name",
        "district_name",
        "commodity",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain: {sorted(required_columns)}"
        )

    for column in ["state_name", "district_name", "commodity"]:
        df[column] = df[column].astype(str).str.strip()

    df["report_date"] = pd.to_datetime(
        df["report_date"], errors="coerce"
    )

    df["modal_price"] = pd.to_numeric(
        df["modal_price"], errors="coerce"
    )

    df = df[
        (df["state_name"].str.casefold() == SUPPORTED_STATE.casefold())
        & (df["district_name"].str.casefold() == SUPPORTED_MARKET.casefold())
        & (df["commodity"].str.casefold() == SUPPORTED_COMMODITY.casefold())
    ]

    df = df.dropna(subset=["report_date", "modal_price"])
    df = df[df["modal_price"] > 0]
    df = df.sort_values("report_date")
    df = df.drop_duplicates("report_date", keep="last")

    if df.empty:
        raise ValueError("No valid Sambhal onion price observations found.")

    return (
        df.set_index("report_date")["modal_price"]
        .sort_index()
    )


# ============================================================
# READ SVR CONFIGURATION
# ============================================================

@lru_cache(maxsize=1)
def get_svr_config():

    if not SVR_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"SVR configuration not found: {SVR_CONFIG_PATH}"
        )

    import json

    with SVR_CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# READ SAVED SVR FORECAST
# ============================================================

def read_svr_forecast(horizon: int):

    if not SVR_FORECAST_PATH.exists():
        raise FileNotFoundError(
            "SVR forecast not found. Run train_svr_percentage.py first."
        )

    df = pd.read_csv(SVR_FORECAST_PATH)

    required_columns = {
        "report_date",
        "predicted_modal_price",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "SVR forecast CSV must contain report_date "
            "and predicted_modal_price."
        )

    df["report_date"] = pd.to_datetime(
        df["report_date"], errors="coerce"
    )

    df["predicted_modal_price"] = pd.to_numeric(
        df["predicted_modal_price"], errors="coerce"
    )

    df = df.dropna(
        subset=["report_date", "predicted_modal_price"]
    )

    df = df[df["predicted_modal_price"] >= 0]
    df = df.sort_values("report_date")
    df = df.drop_duplicates("report_date", keep="last")
    df = df.head(horizon)

    if df.empty:
        raise ValueError("No valid SVR forecast records found.")

    forecast = [
        {
            "report_date": row["report_date"].date().isoformat(),
            "predicted_modal_price": round(
                float(row["predicted_modal_price"]), 2
            ),
            "unit": PRICE_UNIT,
        }
        for _, row in df.iterrows()
    ]

    config = get_svr_config()

    latest_date = None
    configured_date = config.get("latest_observation_date")

    if configured_date:
        parsed = pd.to_datetime(configured_date, errors="coerce")
        if not pd.isna(parsed):
            latest_date = parsed.date()

    if latest_date is None:
        prices = get_price_series()
        latest_timestamp = prices.last_valid_index()

        if latest_timestamp is not None:
            latest_date = latest_timestamp.date()

    days_since_data = (
        (date.today() - latest_date).days
        if latest_date is not None
        else None
    )

    return {
        "model": "Percentage-Change RBF SVR",
        "commodity": SUPPORTED_COMMODITY,
        "market": SUPPORTED_MARKET,
        "state": SUPPORTED_STATE,
        "unit": PRICE_UNIT,
        "horizon_days": len(forecast),
        "latest_observation_date": (
            latest_date.isoformat() if latest_date else None
        ),
        "days_since_latest_observation": days_since_data,
        "data_is_stale": (
            days_since_data is None or days_since_data > 14
        ),
        "forecast": forecast,
        "metrics": config.get("test_metrics", {}),
        "disclaimer": (
            "SVR predictions are estimates based on historical "
            "Sambhal onion prices. They are not guaranteed market prices."
        ),
    }


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/")
def root():
    return {
        "message": "Mandi Price Intelligence API is running.",
        "model": "Percentage-Change RBF SVR",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health")
def health():

    return {
        "status": "ok",
        "historical_data_exists": DATA_PATH.exists(),
        "svr_forecast_exists": SVR_FORECAST_PATH.exists(),
        "svr_config_exists": SVR_CONFIG_PATH.exists(),
        "model": "Percentage-Change RBF SVR",
    }


@app.get("/api/model/info")
def model_info():

    try:
        config = get_svr_config()

    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return {
        "model": config.get(
            "model_name", "Percentage-Change RBF SVR"
        ),
        "commodity": SUPPORTED_COMMODITY,
        "market": SUPPORTED_MARKET,
        "state": SUPPORTED_STATE,
        "metrics": config.get("test_metrics", {}),
        "persistence_metrics": config.get(
            "persistence_metrics", {}
        ),
        "best_parameters": config.get("best_parameters", {}),
        "training_rows": config.get("training_rows"),
        "test_rows": config.get("test_rows"),
        "latest_observation_date": config.get(
            "latest_observation_date"
        ),
    }


@app.get("/api/prices")
def historical_prices(
    commodity: str = Query(default="Onion"),
    market: str = Query(default="Sambhal"),
    limit: int = Query(default=90, ge=1, le=1740),
):

    if commodity.casefold() != SUPPORTED_COMMODITY.casefold():
        raise HTTPException(status_code=404, detail="Onion only.")

    if market.casefold() != SUPPORTED_MARKET.casefold():
        raise HTTPException(status_code=404, detail="Sambhal only.")

    try:
        prices = get_price_series().dropna().tail(limit)

    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return {
        "commodity": SUPPORTED_COMMODITY,
        "market": SUPPORTED_MARKET,
        "state": SUPPORTED_STATE,
        "unit": PRICE_UNIT,
        "count": len(prices),
        "prices": [
            {
                "report_date": timestamp.date().isoformat(),
                "modal_price": round(float(price), 2),
                "unit": PRICE_UNIT,
            }
            for timestamp, price in prices.items()
        ],
    }


@app.get("/api/forecasts")
@app.get("/api/svr-forecasts")
def forecasts(
    commodity: str = Query(default="Onion"),
    market: str = Query(default="Sambhal"),
    horizon: int = Query(default=7, ge=1, le=7),
):

    if commodity.casefold() != SUPPORTED_COMMODITY.casefold():
        raise HTTPException(status_code=404, detail="Onion only.")

    if market.casefold() != SUPPORTED_MARKET.casefold():
        raise HTTPException(status_code=404, detail="Sambhal only.")

    try:
        return read_svr_forecast(horizon)

    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/api/integrity/status")
def integrity_status():

    try:
        prices = get_price_series()
        latest_date = prices.last_valid_index()

    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return {
        "dataset": DATA_PATH.name,
        "valid_observations": int(prices.notna().sum()),
        "first_observation_date": (
            prices.first_valid_index().date().isoformat()
        ),
        "latest_observation_date": latest_date.date().isoformat(),
        "positive_prices_only": bool((prices > 0).all()),
    }
