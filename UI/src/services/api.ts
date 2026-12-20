
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export type Commodity = "Onion" | "Potato" | "Tomato";

export type PricePoint = {
  date: string;
  price: number;
};

export type ForecastPoint = {
  date: string;
  price: number;
};

export type ForecastResponse = {
  points: ForecastPoint[];
  stale: boolean;
  latestHistoricalDate: string | null;
  message: string | null;
  raw: Record<string, unknown>;
};

export type ModelInfo = {
  model?: string;
  commodity?: string;
  market?: string;
  state?: string;
  metrics?: Record<string, number>;
  persistence_metrics?: Record<string, number>;
  best_parameters?: Record<string, unknown>;
  training_rows?: number;
  test_rows?: number;
  usable_samples?: number;
  latest_observation_date?: string | null;
  [key: string]: unknown;
};

export type HealthResponse = {
  status?: string;
  model?: string;
  market?: string;
  commodities?: Record<
    string,
    {
      historical_data_exists?: boolean;
      svr_forecast_exists?: boolean;
      svr_config_exists?: boolean;
    }
  >;
  [key: string]: unknown;
};

export type IntegrityResponse = {
  dataset?: string;
  commodity?: string;
  market?: string;
  valid_observations?: number;
  first_observation_date?: string;
  latest_observation_date?: string;
  positive_prices_only?: boolean;
  [key: string]: unknown;
};

async function request<T>(path: string): Promise<T> {
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`);
  } catch {
    throw new Error(
      "Cannot connect to the backend. Check that the FastAPI server is running."
    );
  }

  if (!response.ok) {
    let detail = response.statusText;

    try {
      const errorBody = await response.json();
      detail =
        errorBody?.detail ||
        errorBody?.message ||
        JSON.stringify(errorBody);
    } catch {
      // Keep the HTTP status text if the response is not JSON.
    }

    throw new Error(`API error (${response.status}): ${detail}`);
  }

  return response.json() as Promise<T>;
}

function buildQuery(params: Record<string, string | number>): string {
  return new URLSearchParams(
    Object.entries(params).map(([key, value]) => [key, String(value)])
  ).toString();
}

function parsePrice(value: unknown): number | null {
  const parsed = Number(value);

  return Number.isFinite(parsed) ? parsed : null;
}

function parseDate(value: unknown): string | null {
  if (typeof value !== "string" || !value.trim()) {
    return null;
  }

  const parsed = new Date(value);

  if (Number.isNaN(parsed.getTime())) {
    return null;
  }

  return value.slice(0, 10);
}

// ============================================================
// HEALTH
// ============================================================

export async function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/api/health");
}

// ============================================================
// HISTORICAL PRICES
// ============================================================

export async function getPrices(
  limit = 365,
  commodity: Commodity = "Onion"
): Promise<PricePoint[]> {
  const query = buildQuery({
    commodity,
    market: "Sambhal",
    limit,
  });

  const response = await request<{
    prices?: Array<{
      report_date?: string;
      date?: string;
      modal_price?: number | string;
      price?: number | string;
    }>;
  }>(`/api/prices?${query}`);

  if (!Array.isArray(response.prices)) {
    return [];
  }

  return response.prices
    .map((row) => {
      const date = parseDate(row.report_date ?? row.date);
      const price = parsePrice(row.modal_price ?? row.price);

      if (!date || price === null) {
        return null;
      }

      return { date, price };
    })
    .filter((point): point is PricePoint => point !== null)
    .sort((a, b) => a.date.localeCompare(b.date));
}

// ============================================================
// FORECASTS
// ============================================================

export async function getForecast(
  horizon = 7,
  commodity: Commodity = "Onion"
): Promise<ForecastResponse> {
  const query = buildQuery({
    commodity,
    market: "Sambhal",
    horizon,
  });

  const raw = await request<Record<string, unknown>>(
    `/api/forecasts?${query}`
  );

  const forecastRows = Array.isArray(raw.forecast)
    ? (raw.forecast as Array<Record<string, unknown>>)
    : [];

  const points = forecastRows
    .map((row) => {
      const date = parseDate(
        row.report_date ?? row.date ?? row.forecast_date
      );

      const price = parsePrice(
        row.predicted_modal_price ?? row.predicted_price ?? row.price
      );

      if (!date || price === null) {
        return null;
      }

      return { date, price };
    })
    .filter((point): point is ForecastPoint => point !== null)
    .sort((a, b) => a.date.localeCompare(b.date));

  const latestHistoricalDate = parseDate(
    raw.latest_observation_date
  );

  const dataIsStale = raw.data_is_stale === true;
  const forecastIsStale = raw.forecast_is_stale === true;

  return {
    points,
    stale: dataIsStale || forecastIsStale,
    latestHistoricalDate,
    message:
      typeof raw.disclaimer === "string"
        ? raw.disclaimer
        : null,
    raw,
  };
}

// ============================================================
// MODEL INFORMATION
// ============================================================

export async function getModelInfo(
  commodity: Commodity = "Onion"
): Promise<ModelInfo> {
  const query = buildQuery({ commodity });

  return request<ModelInfo>(`/api/model/info?${query}`);
}

// ============================================================
// DATA INTEGRITY
// ============================================================

export async function getIntegrity(
  commodity: Commodity = "Onion"
): Promise<IntegrityResponse> {
  const query = buildQuery({ commodity });

  return request<IntegrityResponse>(
    `/api/integrity/status?${query}`
  );
}
