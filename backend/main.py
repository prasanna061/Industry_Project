
from datetime import date
from functools import lru_cache
from pathlib import Path
import json

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "research"
MODEL_DIR = BASE_DIR / "models" / "updated"

SUPPORTED_MARKET = "Sambhal"
SUPPORTED_STATE = "Uttar Pradesh"
PRICE_UNIT = "Rs/quintal"

COMMODITY_CONFIG = {
    "onion": {
        "name": "Onion",
        "data": DATA_DIR / "sambhal_onion_daily.csv",
        "model_dir": MODEL_DIR / "svr_percentage",
        "forecast": "svr_percentage_forecast_7_days.csv",
        "config": "svr_percentage_config.json",
    },
    "potato": {
        "name": "Potato",
        "data": DATA_DIR / "sambhal_potato_daily.csv",
        "model_dir": MODEL_DIR / "svr_percentage_potato",
        "forecast": "svr_percentage_potato_forecast_7_days.csv",
        "config": "svr_percentage_potato_config.json",
    },
    "tomato": {
        "name": "Tomato",
        "data": DATA_DIR / "sambhal_tomato_daily.csv",
        "model_dir": MODEL_DIR / "svr_percentage_tomato",
        "forecast": "svr_percentage_tomato_forecast_7_days.csv",
        "config": "svr_percentage_tomato_config.json",
    },
}


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Mandi Price Intelligence API",
    description=(
        "Mandi price forecasting using separate "
        "Percentage-Change RBF SVR models for Onion, Potato and Tomato."
    ),
    version="3.0.0",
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
# COMMODITY HELPERS
# ============================================================

def get_commodity_config(commodity: str):
    key = commodity.strip().casefold()

    if key not in COMMODITY_CONFIG:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Unsupported commodity: {commodity}. "
                "Supported commodities are Onion, Potato and Tomato."
            ),
        )

    return COMMODITY_CONFIG[key]


def get_artifact_paths(commodity: str):
    config = get_commodity_config(commodity)
    model_dir = config["model_dir"]

    return {
        "data": config["data"],
        "forecast": model_dir / config["forecast"],
        "config": model_dir / config["config"],
    }


# ============================================================
# HISTORICAL DATA
# ============================================================

@lru_cache(maxsize=3)
def get_price_series(commodity: str):

    paths = get_artifact_paths(commodity)
    data_path = paths["data"]

    if not data_path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    # Support both the older API schema and the new research schema.
    date_column = (
        "date" if "date" in df.columns
        else "report_date" if "report_date" in df.columns
        else None
    )

    if date_column is None or "modal_price" not in df.columns:
        raise ValueError(
            f"{data_path.name} must contain date and modal_price columns."
        )

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce",
    )

    df["modal_price"] = pd.to_numeric(
        df["modal_price"],
        errors="coerce",
    )

    # Research datasets are already commodity-specific and market-specific.
    # Apply additional filtering if these columns are present.
    if "market" in df.columns:
        df["market"] = df["market"].astype(str).str.strip()
        df = df[
            df["market"].str.casefold()
            == SUPPORTED_MARKET.casefold()
        ]

    if "commodity" in df.columns:
        df["commodity"] = df["commodity"].astype(str).str.strip()
        df = df[
            df["commodity"].str.casefold()
            == commodity.casefold()
        ]

    df = df.dropna(subset=[date_column, "modal_price"])
    df = df[df["modal_price"] > 0]

    df = df.sort_values(date_column)
    df = df.drop_duplicates(date_column, keep="last")

    if df.empty:
        raise ValueError(
            f"No valid {commodity} price observations found "
            f"for {SUPPORTED_MARKET}."
        )

    prices = (
        df.set_index(date_column)["modal_price"]
        .sort_index()
    )

    prices.index.name = "report_date"

    return prices


# ============================================================
# READ SVR CONFIGURATION
# ============================================================

@lru_cache(maxsize=3)
def get_svr_config(commodity: str):

    paths = get_artifact_paths(commodity)
    config_path = paths["config"]

    if not config_path.exists():
        raise FileNotFoundError(
            f"SVR configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# READ SAVED SVR FORECAST
# ============================================================

def read_svr_forecast(commodity: str, horizon: int):

    paths = get_artifact_paths(commodity)
    forecast_path = paths["forecast"]

    if not forecast_path.exists():
        raise FileNotFoundError(
            f"SVR forecast not found for {commodity}. "
            "Train the commodity model first."
        )

    df = pd.read_csv(forecast_path)

    # Onion's updated baseline and the new commodity scripts
    # use the date column. Older artifacts may use report_date.
    date_column = (
        "date" if "date" in df.columns
        else "report_date" if "report_date" in df.columns
        else None
    )

    required_columns = {
        "predicted_modal_price",
    }

    if date_column is None or not required_columns.issubset(df.columns):
        raise ValueError(
            "Forecast CSV must contain date and predicted_modal_price."
        )

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce",
    )

    df["predicted_modal_price"] = pd.to_numeric(
        df["predicted_modal_price"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[date_column, "predicted_modal_price"]
    )

    df = df[df["predicted_modal_price"] >= 0]
    df = df.sort_values(date_column)
    df = df.drop_duplicates(date_column, keep="last")
    df = df.head(horizon)

    if df.empty:
        raise ValueError(
            f"No valid forecast records found for {commodity}."
        )

    forecast = [
        {
            "report_date": row[date_column].date().isoformat(),
            "predicted_modal_price": round(
                float(row["predicted_modal_price"]), 2
            ),
            "unit": PRICE_UNIT,
        }
        for _, row in df.iterrows()
    ]

    config = get_svr_config(commodity)

    # Get the latest date from the model configuration.
    latest_date = None
    configured_date = config.get("latest_observation_date")

    if configured_date:
        parsed = pd.to_datetime(
            configured_date,
            errors="coerce",
        )

        if not pd.isna(parsed):
            latest_date = parsed.date()

    # Fallback to the historical dataset if config has no date.
    if latest_date is None:
        prices = get_price_series(commodity)
        latest_timestamp = prices.last_valid_index()

        if latest_timestamp is not None:
            latest_date = latest_timestamp.date()

    days_since_data = (
        (date.today() - latest_date).days
        if latest_date is not None
        else None
    )

    last_forecast_date = (
        pd.to_datetime(forecast[-1]["report_date"]).date()
        if forecast
        else None
    )

    forecast_is_stale = (
        last_forecast_date is None
        or last_forecast_date < date.today()
    )

    return {
        "model": config.get(
            "model_name",
            "Percentage-Change RBF SVR",
        ),
        "commodity": get_commodity_config(commodity)["name"],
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

        "last_forecast_date": (
            last_forecast_date.isoformat()
            if last_forecast_date else None
        ),

        "forecast_is_stale": forecast_is_stale,

        "forecast": forecast,

        "metrics": config.get("test_metrics", {}),
        "persistence_metrics": config.get(
            "persistence_metrics", {}
        ),

        "disclaimer": (
            "SVR predictions are estimates based on historical "
            f"{commodity} prices from Sambhal. They are not "
            "guaranteed market prices. Check the data and forecast "
            "dates before using these predictions."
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
        "supported_commodities": [
            "Onion",
            "Potato",
            "Tomato",
        ],
        "market": SUPPORTED_MARKET,
        "docs": "/docs",
        "health": "/api/health",
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
def health():

    commodity_status = {}

    for key, config in COMMODITY_CONFIG.items():

        model_dir = config["model_dir"]

        data_path = config["data"]
        forecast_path = model_dir / config["forecast"]
        config_path = model_dir / config["config"]

        commodity_status[config["name"]] = {
            "historical_data_exists": data_path.exists(),
            "svr_forecast_exists": forecast_path.exists(),
            "svr_config_exists": config_path.exists(),
        }

    return {
        "status": "ok",
        "model": "Percentage-Change RBF SVR",
        "market": SUPPORTED_MARKET,
        "commodities": commodity_status,
    }


# ============================================================
# MODEL INFORMATION
# ============================================================

@app.get("/api/model/info")
def model_info(
    commodity: str = Query(default="Onion"),
):

    try:
        config = get_svr_config(commodity)

    except HTTPException:
        raise

    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    return {
        "model": config.get(
            "model_name",
            "Percentage-Change RBF SVR",
        ),
        "commodity": get_commodity_config(commodity)["name"],
        "market": SUPPORTED_MARKET,
        "state": SUPPORTED_STATE,

        "metrics": config.get("test_metrics", {}),

        "persistence_metrics": config.get(
            "persistence_metrics", {}
        ),

        "best_parameters": config.get(
            "best_parameters", {}
        ),

        "training_rows": config.get("training_rows"),
        "test_rows": config.get("test_rows"),
        "usable_samples": config.get("usable_samples"),

        "latest_observation_date": config.get(
            "latest_observation_date"
        ),
    }


# ============================================================
# HISTORICAL PRICES
# ============================================================

@app.get("/api/prices")
def historical_prices(
    commodity: str = Query(default="Onion"),
    market: str = Query(default="Sambhal"),
    limit: int = Query(default=90, ge=1, le=1740),
):

    if market.casefold() != SUPPORTED_MARKET.casefold():
        raise HTTPException(
            status_code=404,
            detail="Only Sambhal market is currently supported.",
        )

    try:
        get_commodity_config(commodity)
        prices = get_price_series(commodity).dropna().tail(limit)

    except HTTPException:
        raise

    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    return {
        "commodity": get_commodity_config(commodity)["name"],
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


# ============================================================
# SVR FORECASTS
# ============================================================

@app.get("/api/forecasts")
@app.get("/api/svr-forecasts")
def forecasts(
    commodity: str = Query(default="Onion"),
    market: str = Query(default="Sambhal"),
    horizon: int = Query(default=7, ge=1, le=7),
):

    if market.casefold() != SUPPORTED_MARKET.casefold():
        raise HTTPException(
            status_code=404,
            detail="Only Sambhal market is currently supported.",
        )

    try:
        get_commodity_config(commodity)
        return read_svr_forecast(commodity, horizon)

    except HTTPException:
        raise

    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        OSError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


# ============================================================
# DATA INTEGRITY
# ============================================================

@app.get("/api/integrity/status")
def integrity_status(
    commodity: str = Query(default="Onion"),
):

    try:
        get_commodity_config(commodity)
        prices = get_price_series(commodity)

    except HTTPException:
        raise

    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    return {
        "dataset": get_artifact_paths(commodity)["data"].name,
        "commodity": get_commodity_config(commodity)["name"],
        "market": SUPPORTED_MARKET,

        "valid_observations": int(prices.notna().sum()),

        "first_observation_date": (
            prices.first_valid_index().date().isoformat()
        ),

        "latest_observation_date": (
            prices.last_valid_index().date().isoformat()
        ),

        "positive_prices_only": bool(
            (prices > 0).all()
        ),
    }
