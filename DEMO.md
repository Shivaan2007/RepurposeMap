# Running RepurposeMap locally

Runs the API and the web app together. No API keys, GPU or PrimeKG download are needed: the 105 precomputed rankings are in the repository.

## Prerequisites

- Python 3.12+
- Node.js 22

## Backend

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[api]"
uvicorn repurposemap.api.app:app --reload
```

It runs on port 8000. Interactive API docs are at `localhost:8000/docs`.

Production start command, using the port the host provides:

```bash
uvicorn repurposemap.api.app:app --host 0.0.0.0 --port "${PORT:-8000}"
```

## Frontend

In a second terminal, from the repository root:

```bash
(cd web/client && npm ci)
cd web/app
npm ci
npm run dev
```

It runs on port 5173 and forwards `/api` and `/health` to port 8000, so start the backend first.

To build against a separately hosted API:

```bash
VITE_API_BASE_URL=https://api.example.com npm run build
```

The output in `web/app/dist/` can go on any static host.

## Environment variables

| Variable | Where | Purpose | Default |
|---|---|---|---|
| `REPURPOSEMAP_CORS_ORIGINS` | Backend | Comma-separated origins allowed to call the API | The Vite dev server |
| `VITE_API_BASE_URL` | Frontend, build time | API address | Same origin |
| `VITE_PLAUSIBLE_DOMAIN` | Frontend, build time | Optional page analytics | Off |

No secrets are needed.

### Example split-deployment configuration

```text
REPURPOSEMAP_CORS_ORIGINS=https://<frontend-domain>
VITE_API_BASE_URL=https://<backend-domain>
```

The hosted version is described in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Smoke test

With the backend running:

```bash
./scripts/smoke_test.sh
```

For a hosted API, pass its address and the allowed frontend origin:

```bash
./scripts/smoke_test.sh https://repurposemap-api.onrender.com https://repurposemap.vercel.app
```

It checks health, CORS, the API schema, honest "not available" responses, and that no secret-shaped values are exposed.

## Known limitations

- Rankings exist for 105 diseases and are precomputed. Any other disease returns `not_available`.
- 70 of the 105 rankings include explanation paths. The rest have scores only.
- Evidence and biology lookups run during the request, so a slow source slows the response. Results are not cached.
- The API has no rate limiting.
- The notebook is stored in the browser and is lost if site data is cleared.

For a guided tour, see [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).
