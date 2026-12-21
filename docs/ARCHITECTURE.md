# Architecture

```
Python research engine (ml/)  ->  FastAPI + Pydantic (ml/src/repurposemap/api/)
    ->  OpenAPI schema (openapi.json)
    ->  generated TypeScript client (web/client)
    ->  React research workspace (web/app)
```

See `API.md` for the endpoint-level contract. This document covers the
pieces around it: what loads when, what's on disk vs. in a live request,
and where each layer's boundary is.

## Layers

**Graph + research engine** (`ml/src/repurposemap/{graph,embeddings,evaluation,
scoring,ranking}`). Loads PrimeKG into memory (`graph/loader.py`), computes
path/TransE/R-GCN scores, runs the offline evaluation harnesses (disease-held-out
splits, leakage checks, case-study replay). This code runs offline -- on a
laptop or a Kaggle/Colab GPU session -- and produces artifacts under
`ml/experiments/*.json`, never inside a live API request.

**Provenance** (`ml/src/repurposemap/provenance`). Reads `ml/experiments/*.json`
to answer "is a model configured for live inference right now?" honestly.
`GET /api/v1/system/info` calls it to report `model.available` /
`inference_eligible`. Both are `False` on the deployed service: the final
R-GCN experiment record exists, but no checkpoint is configured, because
rankings are served from precomputed files rather than computed live.

**Live API** (`ml/src/repurposemap/api`, served by FastAPI/uvicorn). Ten
routes: `/health`, `/ready`, `/api/v1/system/info`, `/api/v1/rank`,
`/api/v1/rank/diseases`, `/api/v1/evidence`, `/api/v1/disease-biology`,
`/api/v1/disease-genes`, `/api/v1/target-scorecard` and
`/api/v1/candidate-context`. **None of these loads PrimeKG or computes its
file fingerprint** (`ml/tests/test_api_no_graph_load.py` asserts this for
health and system-info directly; evidence and biology routes call external
APIs, and the ranking routes read only `data/serving/*.json`). The live
service therefore holds no graph in memory and ships no multi-GB data file.

**Serving** (`ml/src/repurposemap/serving`). Lets `/api/v1/rank` answer with a
precomputed ranking. `schemas.py` defines `CandidateRankingBundle` (the
on-disk contract); `loader.py` reads and validates bundles from
`data/serving/*.json`; `explanation_paths.py` attaches graph paths to already
ranked candidates; `export_rankings.py` is the offline CLI that writes a
bundle from an approved candidate list. This package never computes a
ranking. `data/serving/` holds 105 bundles exported from the final R-GCN
checkpoint, 70 of them with explanation paths.

**Evidence/safety domain** (`ml/src/repurposemap/evidence`). Four live
adapters (PubMed, ClinicalTrials.gov, openFDA, DailyMed), each raising its own
typed error rather than returning an empty/fabricated result. `/api/v1/evidence`
queries all four synchronously, on the request thread -- see API.md for why,
and the plan to move this to a background job once that infrastructure exists.

**Disease biology domain** (`ml/src/repurposemap/biology`). One live adapter
(Open Targets), backing disease biology, the full gene list, the target
scorecard and per-candidate disease context. Also synchronous, same reason.

**Frontend** (`web/app`). A Vite/React app with one view per workflow step, each
calling its own endpoint through the generated `RepurposeMapClient`
(`web/client`). The selected disease and candidate are shared across views
(`App.tsx`), and the notebook is kept in the browser's local storage. Reactome
pathway figures are requested by the browser directly from reactome.org.

## How rankings are served

`POST /api/v1/rank` returns precomputed R-GCN rankings, never live inference:

1. **Offline**, `ml/scripts/export_model_rankings.py` scores all 7,957 drugs for a
   disease with the final checkpoint and writes the top 10 to `data/serving/`.
2. **Online**, `loader.py` and `api/ranking.py` read those files. A disease with a
   bundle returns `model_status: "ready"` and `serving_mode: "precomputed"`.
   Any other disease returns `model_status: "not_available"` and no candidates.

Adding a disease is a data step, not a code change: see
[EXPAND_RANKINGS.md](EXPAND_RANKINGS.md). Results and their limits are in
[FINAL_RESULTS.md](FINAL_RESULTS.md).

## Directory map

```
ml/src/repurposemap/
├── adapters/        # PrimeKG CSV -> graph loader, file fingerprinting
├── api/              # FastAPI app, routers, Pydantic schemas (the live service)
├── biology/          # Open Targets domain (disease biology, target scorecard)
├── cli.py            # `repurposemap` command-line entry point
├── embeddings/        # TransE / R-GCN model + training code (offline, GPU)
├── evaluation/        # disease-held-out splits, metrics, baselines, case studies
├── evidence/          # PubMed / ClinicalTrials.gov / openFDA / DailyMed adapters
├── graph/             # in-memory graph, search, path-finding, stats
├── hypothesis.py      # future researcher-facing assembly of score+evidence+safety
├── provenance/        # experiment-record-backed "is a model really available" service
├── ranking/           # path-count drug ranking (used by the path baseline, not the API)
├── scoring/           # path-quality / hub / promiscuity heuristics
└── serving/           # CandidateRankingBundle schema, loader, offline exporter

data/
├── raw/               # large raw datasets (PrimeKG), gitignored, never committed
├── sample/            # small committed samples for tests/dev
└── serving/           # precomputed CandidateRankingBundle files, one per disease (105)

web/
├── app/               # React research workspace (what a researcher opens)
└── client/            # generated TypeScript client from openapi.json
```
