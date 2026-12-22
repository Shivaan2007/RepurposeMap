# Deployment

How the hosted version is set up and why. For step-by-step instructions, see [DEPLOY_RUNBOOK.md](DEPLOY_RUNBOOK.md).

| Part | Host | Address | Configuration |
|---|---|---|---|
| Frontend | Vercel | https://repurposemap.vercel.app | [`web/app/vercel.json`](../web/app/vercel.json) |
| API | Render, free tier | https://repurposemap-api.onrender.com | [`render.yaml`](../render.yaml) |

Both deploy automatically from `main`. No database, queue or secret is used.

## Configuration

- **CORS.** `REPURPOSEMAP_CORS_ORIGINS` lists the origins allowed to call the API. It is never combined with credentials, because the API uses no cookies.
- **API address.** `VITE_API_BASE_URL` is built into the frontend, so changing it needs a new build.
- **Port.** The start command reads the host's `PORT`.
- **Health.** Render checks `/health`. `/ready` also loads the ranking files.
- **API keys.** None are read. The PubMed and openFDA adapters accept an optional key in code, but the API does not pass one.

## Startup and memory

The API never loads PrimeKG, a checkpoint or PyTorch. `ml/tests/test_api_no_graph_load.py` checks that the health and system-info routes do not touch the graph. The `api` install extra leaves out PyTorch, pandas and NetworkX, which keeps the service small enough for a free tier.

## Outbound network

The API needs outbound HTTPS to PubMed, ClinicalTrials.gov, openFDA, DailyMed and Open Targets. The browser contacts Reactome directly.

## Serving strategy

Rankings are **precomputed**, not live inference:

1. `ml/scripts/export_model_rankings.py` scores all 7,957 drugs for a disease with the final R-GCN checkpoint and writes the top 10 to `data/serving/`.
2. The API reads and validates those files.
3. Each response is marked `serving_mode: "precomputed"` and carries the method, candidate universe and generation time.

Live inference would put the graph and checkpoint in the API's memory, which does not suit a free tier. It is not implemented. To add diseases, see [EXPAND_RANKINGS.md](EXPAND_RANKINGS.md).

## Known constraints

- The free API tier sleeps when idle. The first request afterwards can take 30 to 60 seconds.
- Evidence lookups run during the request, with no cache or rate limiting.
- Vercel preview builds cannot call the API, because only the production origins are allowed.
