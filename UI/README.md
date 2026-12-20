
# Mandi Price Intelligence — Frontend

The frontend is a React 18 and TypeScript dashboard built with Vite. It communicates with the FastAPI backend to display historical mandi prices, commodity forecasts, model information, and data-integrity information.

## Technology Stack

- React 18
- TypeScript
- Vite
- Recharts
- Lucide React

## Setup

From this directory:

```powershell
npm install
```

Create a `.env.local` file:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

The environment variable should point to the running backend. For a deployed application, replace the local URL with the deployed API URL.

Do not store secrets in frontend environment variables.

## Running the Frontend

Start the development server:

```powershell
npm run dev
```

Create a production build:

```powershell
npm run build
```

Preview the production build:

```powershell
npm run preview
```

## Source Structure

```text
UI/
├── src/
│   ├── App.tsx
│   ├── main.tsx
│   ├── services/
│   └── styles.css
│
└── README.md
```

### Important Files

| File | Purpose |
|---|---|
| `src/main.tsx` | React application entry point. |
| `src/App.tsx` | Main dashboard component and page composition. |
| `src/services/api.ts` | Backend API URL configuration and HTTP request functions. |
| `src/styles.css` | Global styling and dashboard layout. |

## Backend Communication

The API service reads:

```typescript
import.meta.env.VITE_API_BASE_URL
```

If the environment variable is not set, it falls back to:

```text
http://127.0.0.1:8000
```

The frontend currently works with the Sambhal market and Onion, Potato, and Tomato commodity data.

## Troubleshooting

If the dashboard cannot retrieve data:

1. Confirm the backend is running.
2. Check `http://127.0.0.1:8000/api/health`.
3. Verify `VITE_API_BASE_URL` in `.env.local`.
4. Restart the Vite server after changing environment variables.
5. Inspect browser developer tools for network or CORS errors.

Forecast generation and model training are handled by the backend, not the frontend.
