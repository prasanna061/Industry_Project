
# Mandi Price Intelligence

A data-driven mandi price monitoring and short-term forecasting application for **Sambhal, Uttar Pradesh**. The dashboard focuses on **Onion, Potato, and Tomato**, presenting historical daily prices and model-generated forecasts for up to seven days.

## Project Overview

The goal of Mandi Price Intelligence is to make historical mandi prices and short-term price trends easier to understand through a web-based dashboard.

- **Market:** Sambhal, Uttar Pradesh
- **Commodities:** Onion, Potato, Tomato
- **Price unit:** Indian Rupees per quintal (₹/quintal)
- **Forecast horizon:** Up to 7 days
- **Frontend:** React 18, TypeScript, Vite, Recharts, Lucide React
- **Backend:** Python, FastAPI, Pandas, NumPy
- **Forecasting:** Separate percentage-change RBF Support Vector Regression (SVR) models for each commodity.

## System Architecture

```text
Mandi Price Intelligence
│
├── UI/
│   └── React + TypeScript dashboard
│       └── API service communicates with backend
│
├── backend/
│   ├── main.py
│   ├── data/
│   │   └── research/
│   ├── models/
│   │   └── updated/
│   └── Training and experiment scripts
│
├── dataset/
└── models/
```

The frontend communicates with the FastAPI backend. The backend reads historical CSV data and saved forecast/model artifacts and returns structured JSON responses.

**Important:** The API serves saved forecasts. It does not retrain a forecasting model for every API request.

## Running the Project Locally

### 1. Backend Setup

Open PowerShell from the repository root:

```powershell
cd backend

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

uvicorn main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 2. Frontend Setup

Open another terminal:

```powershell
cd UI
npm install
```

Create a `.env.local` file inside the `UI` directory:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Start the frontend:

```powershell
npm run dev
```

For a production build:

```powershell
npm run build
```

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | API root information |
| `GET /api/health` | Backend health check |
| `GET /api/prices` | Historical commodity prices |
| `GET /api/forecasts` | Forecast records |
| `GET /api/svr-forecasts` | Forecast endpoint alias |
| `GET /api/model/info` | Model information |
| `GET /api/integrity/status` | Data integrity status |

Example requests:

```text
/api/prices?commodity=Onion&market=Sambhal&limit=365

/api/forecasts?commodity=Potato&market=Sambhal&horizon=7

/api/model/info?commodity=Tomato

/api/integrity/status?commodity=Onion
```

## Data and Forecasting

The API currently reads historical daily datasets from:

```text
backend/data/research/
├── sambhal_onion_daily.csv
├── sambhal_potato_daily.csv
└── sambhal_tomato_daily.csv
```

Production forecast artifacts are stored under:

```text
backend/models/updated/
├── svr_percentage/
├── svr_percentage_potato/
└── svr_percentage_tomato/
```

Research and experimental model directories are retained for comparison and are not automatically used by the production API.

Forecast freshness should be checked using the metadata returned by the API. A successful API response does not necessarily mean the forecast was recently regenerated.

## Repository Documentation

- `UI/README.md` — Frontend setup and source structure.
- `backend/README.md` — Backend architecture, scripts, and API details.
- `backend/data/README.md` — Dataset directory overview.
- `backend/data/research/README.md` — Research datasets and their usage.
- `backend/experiments/README.md` — Research and experiment scripts.
- `backend/models/README.md` — Model artifacts and production model locations.

## Important Data Note

The `sambhal_apmc_*` datasets represent an APMC-specific data scope. They should not be mixed with the broader Sambhal daily datasets without an explicit decision about the intended market coverage.
