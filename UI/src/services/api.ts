
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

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

async function request<T>(path: string): Promise<T> {
  let response: Response;

  try {
    response = await fetch(`${API_BASE_URL}${path}`);
  } catch {
    throw new Error("Cannot connect to the backend.");
  }

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(
      `API error (${response.status}): ${detail || response.statusText}`
    );
  }

  return response.json() as Promise<T>;
}

function asObject(value: unknown): Record<string, unknown> {
  return value !== null &&
    typeof value === "object" &&
    !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function findArray(
  response: unknown,
  keys: string[]
): Record<string, unknown>[] {
  if (Array.isArray(response)) {
    return response.map(asObject);
  }

  const object = asObject(response);

  for (const key of keys) {
    if (Array.isArray(object[key])) {
      return (object[key] as unknown[]).map(asObject);
    }
  }

  return [];
}

function firstValue(
  object: Record<string, unknown>,
  keys: string[]
): unknown {
  for (const key of keys) {
    if (object[key] !== undefined && object[key] !== null) {
      return object[key];
    }
  }

  return undefined;
}

function toPrice(value: unknown): number | null {
  const number = Number(value);

  return Number.isFinite(number) && number >= 0
    ? number
    : null;
}

function toDate(value: unknown): string {
  if (value === undefined || value === null) return "";

  const text = String(value);
  const parsed = new Date(text);

  return Number.isNaN(parsed.getTime())
    ? text
    : parsed.toISOString().slice(0, 10);
}

function parseForecast(response: unknown): ForecastResponse {
  const object = asObject(response);

  const rows = findArray(response, [
    "forecast",
    "forecasts",
    "predictions",
    "data",
  ]);

  const points = rows
    .map((row) => ({
      date: toDate(
        firstValue(row, ["report_date", "date", "forecast_date"])
      ),
      price: toPrice(
        firstValue(row, [
          "predicted_modal_price",
          "predicted_price",
          "price",
        ])
      ),
    }))
    .filter(
      (point): point is ForecastPoint =>
        Boolean(point.date) && point.price !== null
    );

  const staleValue = object.data_is_stale;
  const latestDate = object.latest_observation_date;
  const message = object.disclaimer;

  return {
    points,
    stale:
      staleValue === true ||
      staleValue === "true" ||
      staleValue === 1,
    latestHistoricalDate: latestDate
      ? toDate(latestDate)
      : null,
    message: message ? String(message) : null,
    raw: object,
  };
}

export async function getHealth(): Promise<Record<string, unknown>> {
  return request("/api/health");
}

export async function getPrices(limit = 365): Promise<PricePoint[]> {
  const response = await request<unknown>(
    `/api/prices?commodity=Onion&market=Sambhal&limit=${limit}`
  );

  return findArray(response, ["prices"])
    .map((row) => ({
      date: toDate(row.report_date),
      price: toPrice(row.modal_price),
    }))
    .filter(
      (point): point is PricePoint =>
        Boolean(point.date) && point.price !== null
    );
}

export async function getForecast(
  horizon = 7
): Promise<ForecastResponse> {
  const response = await request<unknown>(
    `/api/forecasts?commodity=Onion&market=Sambhal&horizon=${horizon}`
  );

  return parseForecast(response);
}

export async function getModelInfo(): Promise<Record<string, unknown>> {
  return request("/api/model/info");
}

export async function getIntegrity(): Promise<Record<string, unknown>> {
  return request("/api/integrity/status");
}
