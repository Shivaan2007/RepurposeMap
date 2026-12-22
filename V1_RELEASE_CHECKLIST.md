# V1 release status

Status of version 1 against [PLAN.md](PLAN.md), as of 22 December 2026. Earlier dated notes are in the Git history of this file.

## Features

| Feature | Status | Notes |
|---|---|---|
| Disease search | Done | Matches ranked diseases by name; Open Targets resolves other names. There is no separate rare-disease synonym table |
| Ranked candidates | Done | Precomputed top 10 from the final R-GCN for 105 diseases |
| Explanation paths | Done for 70 of 105 | The other rankings have scores only |
| Evidence check | Partial | PubMed and ClinicalTrials.gov are live. The planned "novel / early evidence / already tested" label is not built |
| Safety check | Done | Boxed warnings and contraindications from openFDA and DailyMed |
| Disease biology | Done | Genes, pathways, body systems and Reactome figures |
| Target review | Done | Tractability, prioritisation factors and tissue expression |
| Candidate comparison | Done | Two to four candidates |
| Notebook | Done | Stored in the browser only |
| Research brief | Partial | Markdown only. PDF, citation and CSV exports are not built |
| Results in the app | Partial | The "How well does it work?" page explains the main results. The full tables are in [FINAL_RESULTS.md](docs/FINAL_RESULTS.md) |
| Triage shortlist | Not built | Nothing combines model score, evidence and safety into one list |

## Research

| Item | Status |
|---|---|
| R-GCN selection, final training and single locked-test run | Done: [results](docs/FINAL_RESULTS.md) |
| Significance against TransE | Not computed. TransE's per-disease outcomes were not saved |
| Masked case studies | Done: three in `case_studies/` |
| Time-travel test | Done: [50 diseases](docs/TIME_TRAVEL_RESULTS.md), [all 100](docs/TIME_TRAVEL_RESULTS_100.md) |
| TxGNN comparison | Not done |
| Expert review | Not done |

## Release

| Item | Status |
|---|---|
| Frontend on Vercel and API on Render | Live |
| CI on pull requests and `main` | Running: tests, lint and production build |
| Smoke test against the hosted API | Passing |
| Secrets in the repository | None needed; `.env` files are ignored |
| Licence | Not chosen |

## Test scope

CI installs no PyTorch, so model and training tests are skipped there. To run them, install the `ml` extra. Current counts are in the [README](README.md#tests).
