# RepurposeMap

RepurposeMap is an explainable drug-repurposing research system. It:

- ranks existing drugs as candidates for a disease over a biomedical knowledge graph (PrimeKG)
- explains why a candidate is suggested using the biological graph paths that connect it to the disease
- attaches literature, trial and safety evidence to a drug/disease pair today via live PubMed, ClinicalTrials.gov, openFDA and DailyMed lookups (see "Evidence and safety domain" below) -- this part does not depend on the ranking model existing yet
- is **research decision-support only, not clinical treatment advice**

Every output is a **research hypothesis that requires expert review**.

## Important: research use only

RepurposeMap is **not** a treatment recommendation system. It does not:

- recommend drugs to patients
- give dosing or clinical advice
- claim that any drug treats any disease, or that any ranked candidate is clinically efficacious
- treat a path in the graph as evidence that a drug works. Connectivity in a knowledge graph is not evidence of treatment efficacy.
- treat future evidence/safety lookups (PubMed, ClinicalTrials.gov, DailyMed, openFDA) as anything beyond research context for a human reviewer

## Live demo

- Frontend: https://repurposemap.vercel.app
- API: https://repurposemap-api.onrender.com (`/health`, `/api/v1/system/info`, `/openapi.json`)
- The free API tier sleeps when idle, so the first request after a pause can take 30 to 60 seconds.
- Candidate rankings are **precomputed** for 105 diseases (the locked-test set plus five earlier ones) and served from files, not computed live (`serving_mode: "precomputed"`). Any other disease honestly returns `model_status: "not_available"`.
- Deployment details and how updates reach each side: [docs/DEPLOY_RUNBOOK.md](docs/DEPLOY_RUNBOOK.md).

![Overview for breast cancer: top candidate drugs, top genes, how to read it](docs/screenshots/02-overview.png)

### The workflow

Home (search) -> Overview -> Candidates (each with its Open Targets disease context: clinical stage for this disease and the drug's targets' association with it) -> Biology (an "About this disease" panel from Open Targets, the body systems it files the disease under, Reactome's own pathway figure for the selected candidate, explanation-path chains, all associated genes) -> Targets -> Evidence (literature, trials, safety labels, source status) -> Compare -> Notebook -> Research brief (preview and Markdown download), with a Provenance page showing which artifact each number came from.

| | |
|---|---|
| ![Home](docs/screenshots/01-home.png) | ![Candidates](docs/screenshots/03-ranked-candidates.png) |
| ![Evidence](docs/screenshots/04-evidence-lookup.png) | ![Compare](docs/screenshots/05-compare.png) |
| ![Notebook and research brief](docs/screenshots/06-research-brief.png) | ![A disease with no ranking](docs/screenshots/07-not-ranked-overview.png) |
| ![Disease biology](docs/screenshots/08-disease-biology.png) | ![Target scorecard](docs/screenshots/09-target-scorecard.png) |
| ![Provenance](docs/screenshots/11-provenance.png) | ![How well does it work](docs/screenshots/10-how-well-does-it-work.png) |

All captured at 1440 px wide in light mode, nothing mocked: the overview, candidates, compare and biology shots on 2026-12-21 from the app run locally against the live Open Targets API and the same precomputed rankings the site serves, the rest from the live site on 2026-12-10 (they are unchanged since). Details: [docs/DEMO_MATERIALS.md](docs/DEMO_MATERIALS.md). Which diseases to try, and what each one shows: [docs/DEMO_DISEASES.md](docs/DEMO_DISEASES.md). How the ranked-disease list was widened to 105 (needs the trained checkpoint): [docs/EXPAND_RANKINGS.md](docs/EXPAND_RANKINGS.md).

### Headline results and limits

- Locked test (100 diseases, 498 pairs, evaluated once): R-GCN Hits@10 0.062, MRR 0.033, versus TransE 0.016. Low in absolute terms; a research baseline, not a validated predictor. Full tables: [docs/FINAL_RESULTS.md](docs/FINAL_RESULTS.md).
- Time-travel check (exploratory): R-GCN recovered 1.9% of later-approved pairs, popularity 1.5% (no clear difference), random 0.5%.
- Significance against TransE could not be computed (per-disease outcomes were not saved); this is documented, not hidden.
- Served rankings cover 105 diseases; 70 of the 105 bundles include explanation paths (graph connectivity, not evidence of efficacy), the rest are scores only. The context bar and Provenance page say which artifact produced a ranking; fields the artifact does not record (source commit, model and graph version) are shown as "Not recorded". No clinician has reviewed any output.
- Tech stack: React 18, TypeScript, Vite, hand-written CSS (Tailwind was not used), generated typed API client, FastAPI. Analytics are off unless `VITE_PLAUSIBLE_DOMAIN` is set; no error-monitoring service is connected.

## Architecture

```mermaid
flowchart LR
    A[PrimeKG] --> B[Leakage-safe graph and disease-based splits]
    B --> C[Path / popularity / TransE / R-GCN]
    C --> D[Ranking]
    D --> E[Explanation paths]
    E --> F[Evidence and safety]
    F --> G[FastAPI + OpenAPI]
    G --> H[TypeScript client + React research workspace]
```

Built today: everything up to the ranking for the path, popularity, TransE and R-GCN models (R-GCN's rankings are precomputed for 105 diseases and served from files, see "Live demo"), the typed API, and the React workspace. The path baseline produces explanation paths; 70 of the 105 served R-GCN bundles also carry explanation paths, the others scores only. Evidence and safety are live lookups across PubMed, ClinicalTrials.gov, openFDA and DailyMed, wired into the API and UI (see "Evidence/safety domain" below) -- disease biology and target scorecard (Open Targets) are live as well.

See [API.md](API.md) for the FastAPI / OpenAPI / TypeScript boundary in
detail, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full-stack
layer breakdown, [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for hosting a
split deployment, [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for a live walkthrough
of what's runnable today, [V1_RELEASE_CHECKLIST.md](V1_RELEASE_CHECKLIST.md)
for an honest status of every V1 feature against PLAN.md, and
[docs/FINAL_RELEASE_CHECKLIST.md](docs/FINAL_RELEASE_CHECKLIST.md) for the
exact sequence to run once R-GCN's final checkpoint and locked-test result
exist.

## Project status

**Completed**

- PrimeKG ingestion (real dataset adapter, canonical node IDs, provenance fingerprinting)
- Graph exploration (statistics, entity search, bounded path finding, CLI)
- Path-quality baseline (relation policy, hub and drug-promiscuity penalties, drug ranking)
- Popularity baseline (full 7,957-drug-universe ranking by graph degree)
- Leakage-safe, disease-based evaluation harness (split, training-graph construction, leakage checks, metrics)
- TransE foundation (model, training loop, triples export, CLI commands)
- TransE Stage D GPU profiling (plumbing/throughput validation on a Kaggle T4; not a trained checkpoint or a benchmark result)
- R-GCN foundation (model, leakage-safe message-passing construction, training/checkpoint infrastructure, CLI commands) -- reuses TransE's export package and evaluation harness unchanged
- Full-graph R-GCN GPU feasibility experiments on real PrimeKG (gradient checkpointing tried; the per-relation refinement was reverted) -- see `ml/experiments/rgcn_gpu_feasibility_profile_*.json`
- Sampled R-GCN training: relation-aware neighbor sampler (vectorized), per-batch training, checkpoint/resume across sessions, real-PrimeKG feasibility profile (fanout 15/10, about 4.7 h per epoch projected, no OOM or NaN in a 500-batch run), full-graph no-grad inference profile -- see `ml/experiments/rgcn_sampled_training_profile_*.json` and `rgcn_fullgraph_inference_profile_e79d3e4.json`
- Sampled R-GCN validation search and final-training code, Kaggle runner with a smoke mode ([ml/RGCN_RUNBOOK.md](ml/RGCN_RUNBOOK.md)), and a frozen evaluation protocol ([ml/RGCN_EVALUATION_PROTOCOL.md](ml/RGCN_EVALUATION_PROTOCOL.md))
- Typed API foundation (FastAPI + Pydantic, OpenAPI export, generated TypeScript client)
- Experiment/model provenance layer (`repurposemap.provenance`): reads `ml/experiments/*.json` and reports honest model-eligibility status through `GET /api/v1/system/info`, without loading PrimeKG or a checkpoint
- React research workspace (`web/app`): disease-query UI over the generated TypeScript client, with system-status, candidate, evidence, explanation-path and safety panels wired to the real `/api/v1/rank` + `/api/v1/rank/diseases` endpoints (backed by `repurposemap.serving`'s precomputed-bundle mechanism -- still "not available" today since no bundle exists yet, never a fake ranking), plus a live `EvidenceView` for the real evidence lookup below
- Evidence and safety domain (`repurposemap.evidence`): typed contracts and adapter interfaces, plus four live adapters -- PubMed (E-utilities esearch/efetch -> typed records with PMID, URL, journal, date, abstract and retrieval time; each record's `strength` is a coarse case-report/observational/controlled-trial/systematic-review label derived deterministically from PubMed's own publication-type vocabulary, never from the title or abstract text), ClinicalTrials.gov (API v2 `/studies` -> typed records with NCT ID, URL, status and phase, plus a `strength` from `designModule.studyType`), openFDA (Drug Label API -> typed safety records with the label's boxed-warning/contraindication/warnings text and a DailyMed cross-reference URL), and DailyMed (SPL API v2 `/spls.json` -> typed safety records with the label's own title and publication date). All four are tested against mocked responses only, never run against the live service from this repo's tests. None rates evidence for or against efficacy
- Evidence/safety wired into the API and UI, synchronously: `POST /api/v1/evidence` queries all four sources in-process for one drug/disease pair and returns one `EvidenceBundle` plus a per-source `source_status` (a source failing never drops the others or gets reported as "zero matches"). Synchronous because the background-job infrastructure `PLAN.md`'s tech stack calls for this (Redis + RQ) doesn't exist in this repo yet -- see [API.md](API.md#evidencesafety-domain). The frontend's `EvidenceView` is a thin caller of the same endpoint
- Candidate disease context (`repurposemap.biology`, `POST /api/v1/candidate-context`): for every drug in a ranking, what Open Targets records about it *in the ranked disease* -- its highest clinical stage there, the proteins it acts on, and Open Targets' own association score between each of those proteins and the disease. Shown as a column on the Candidates table, in full in the candidate pane, and in the research brief, each citing Open Targets with the disease it resolved to and when it was retrieved. A drug is matched by exact name only; an unmatched drug says so rather than borrowing a near miss. See [API.md](API.md#disease-biology-domain)
- Disease biology domain (`repurposemap.biology`): a live Open Targets Platform adapter for PLAN.md's researcher-workflow steps 1 and 2. Step 1 ("What goes wrong in this disease?"): the genes most strongly associated with a disease, ranked by genetic evidence, with their Reactome pathways -- `POST /api/v1/disease-biology` + `BiologyView`. Step 2 ("Which proteins are worth hitting?"): one target's tractability, Open Targets' own prioritisation factors, and its highest-expressing tissues, with no disease context -- `POST /api/v1/target-scorecard` + `TargetsView`. Both endpoints synchronous, same reason as evidence -- see [API.md](API.md#disease-biology-domain)
- `RepurposingHypothesis` domain object (`repurposemap.hypothesis`): shows how model score, explanation paths, evidence and safety will assemble once a real model and real adapters exist
- 3-config TransE validation search (Kaggle, GPU) — see [ml/experiments/transe_stage_d_validation_search_606711d.json](ml/experiments/transe_stage_d_validation_search_606711d.json)
- Final TransE training (`search-dim128`, 4 epochs, Kaggle GPU) and the exactly-once locked-test evaluation — see "Final TransE result (locked test)" below and [ml/experiments/transe_stage_d_final_locked_test_c8997e9.json](ml/experiments/transe_stage_d_final_locked_test_c8997e9.json)
- Sampled R-GCN validation search, final training and the single locked-test evaluation: result in [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md) and "Final R-GCN result (locked test)" above ([ml/experiments/rgcn_final_locked_test_ca9313b1.json](ml/experiments/rgcn_final_locked_test_ca9313b1.json))
- Precomputed ranking serving for 105 diseases, 3 masked case studies in `case_studies/`, deployment on Render (API) and Vercel (frontend), see "Live demo"
- Time-travel test (pre-registered): later PubMed/ClinicalTrials.gov evidence for top-ranked pairs that had none at the PrimeKG release date, against popularity and random baselines, see "Time-travel test" below, [`docs/TIME_TRAVEL_RESULTS.md`](docs/TIME_TRAVEL_RESULTS.md) and its extension to all 100 test diseases, [`docs/TIME_TRAVEL_RESULTS_100.md`](docs/TIME_TRAVEL_RESULTS_100.md)

**Not done / out of scope for V1**

- Live model inference, the triage shortlist, the results page in the frontend, the TxGNN comparison, expert review

**Planned**

- A background-job layer (Redis + RQ) and a database (Postgres) so the evidence lookup above moves off the request path, as `PLAN.md`'s tech stack calls for -- today it is a real but synchronous, uncached, request-blocking call

Do not treat anything in "planned" as complete or benchmarked.

## Milestone history

Milestone 1 (exploring the graph) is complete. It covers real PrimeKG integration, canonical node IDs, statistics, entity search, bounded path finding and the CLI.

Milestone 2 added the relation policy, hub and drug-promiscuity penalties, the path-quality score, and the first drug-ranking baseline.

Milestone 3 added disease-based evaluation:

- **Disease-based evaluation.** Known indications are split by *disease ID*, not by edge: every treatment of a held-out disease is removed, all at once, into one training graph. See "why not split by edge" in [ml/README.md](ml/README.md).
- **Explicit leakage checks** that fail loudly if a held-out treatment edge, or a train/test overlap, is found.
- **Model-agnostic metrics.** Filtered rank, Hits@1/3/10 and MRR, built to score any future ranking (the path baseline today, TransE or an R-GCN later) without change.
- **Random-order baseline**, over the same candidates the path baseline found, for a fair comparison.
- **Updated `evaluate-baseline` CLI command**, now disease-based: `--test-diseases`, `--test-fraction`, `--seed`.

A follow-up milestone hardened this evaluation before building TransE on top of it:

- **Reverse-edge leakage protection.** The leakage check now catches a held-out indication edge in *either* direction (`drug -> disease` or `disease -> drug`), not just the forward one.
- **Popularity baseline.** A second non-learning baseline that ranks all 7,957 PrimeKG drug nodes by raw graph degree, computed once from the leakage-safe training graph, fully independent of the path baseline's own candidate search.
- **The existing random baseline is now labeled explicitly as candidate-conditioned** — it shuffles only the path baseline's own discovered candidates, not the full drug universe, which the popularity baseline above now covers.
- **Dataset provenance and a reproducible result artifact.** Every benchmark run can record a PrimeKG file SHA-256, retrieval date, DOI, the exact seed and configuration, and the git commit it ran from.

On a controlled 100-disease, 498-pair benchmark (seed 42), the path baseline scores Hits@10 = 0.086 and MRR = 0.033, against Hits@10 = 0.006 and MRR = 0.0048 for the candidate-conditioned random baseline, and Hits@10 = 0.014 and MRR = 0.0062 for the full-universe popularity baseline — the path baseline is the strongest of the three on every metric. Absolute performance is still weak. This is a small, controlled evaluation, not a validated benchmark, and these numbers are not clinical evidence; the baseline and the harness exist as a comparison point for TransE and R-GCN. Details, plus the smaller 20-disease sanity check, in [ml/README.md](ml/README.md).

Not implemented yet, as of this writing:

- Evidence/safety lookup is real but synchronous and uncached: PubMed, ClinicalTrials.gov, openFDA and DailyMed are all wired into `POST /api/v1/evidence` and `EvidenceView` (see above), but each request queries all four sources in-process rather than through the background-job layer `PLAN.md`'s tech stack calls for.
- The React frontend's ranking view (`web/app`) exists and queries the real `/api/v1/rank` + `/api/v1/rank/diseases` endpoints, backed by a real precomputed-serving mechanism (`repurposemap.serving`), now serving 105 real R-GCN-ranked diseases -- see "Final R-GCN result (locked test)" above and [API.md](API.md). Any other disease still honestly returns `model_status: "not_available"`. The evidence lookup view is real and live.

## Evaluation protocol

The split is **by disease**, not by edge: every indication edge of a held-out disease is removed from training in both directions (`drug -> disease` and `disease -> drug`), all at once. See "Why not split by edge" in [ml/README.md](ml/README.md).

- **100 locked test diseases**, holding out **498 indication pairs**, fixed once by `repurposemap.embeddings.export` and recorded in a local-only `locked_test_manifest.json` (never uploaded to Kaggle, never used for tuning).
- A separate **validation** split (distinct from the locked test) is what the TransE 3-config search used for model selection. The R-GCN search used the same validation split and the same selection rule, and its winner (`rgcn-wide`) is the model evaluated once on the locked test (see [ml/RGCN_EVALUATION_PROTOCOL.md](ml/RGCN_EVALUATION_PROTOCOL.md) and [docs/FINAL_RESULTS.md](docs/FINAL_RESULTS.md)).
- The locked test is evaluated **exactly once**, after final training — `assert_eligible_for_locked_test_evaluation` refuses the run unless the checkpoint is marked `is_final_training`, the manifest's export fingerprint matches the checkpoint's, and the manifest's recomputed content fingerprint matches what the checkpoint recorded as expected.
- Locked-test labels are kept out of the Kaggle training environment entirely; only `triples.npz`, `metadata.json` and `validation_indications.json` are uploaded.
- No test-driven retuning: hyperparameters are chosen on validation metrics, never on the locked test.

Metrics, computed per held-out `(drug, disease)` pair with filtered ranking (`repurposemap.evaluation.metrics`):

- Hits@1, Hits@3, Hits@10
- MRR (mean reciprocal rank)
- Macro Average Precision (mean of each disease's own AP over its candidate universe)
- Micro Average Precision (pooled over all pairs)

**AP means true, non-interpolated Average Precision** (`AP = (1/n_positives) * sum(precision@k for every k where label_k == 1)`), per `repurposemap.evaluation.metrics.average_precision`. Earlier, informal trapezoidal PR-AUC numbers from this project are **not** AP and must not be presented as such.

### Baseline fairness

- The **path baseline** ranks only the bounded candidate set it discovers per disease (at most `max_candidates`, nearest-first).
- The **popularity** and **TransE** baselines rank the full 7,957-drug PrimeKG universe.
- All three share the same held-out pairs and metric formulas, but they are **not a perfectly apples-to-apples candidate-ranking task** — the path baseline's candidate pool is a strict subset of the other two's. Any "N times better" comparison between them should carry this caveat; see "Random baseline (candidate-conditioned)" and "Popularity baseline" in [ml/README.md](ml/README.md) for how each ranking is constructed.

## Final TransE result (locked test)

TransE's final checkpoint (`search-dim128`, embedding_dim=128, L2 distance, margin=1.0, lr=1e-3, 4 negatives per positive, 4 final-training epochs, selected by the 3-config validation search) was evaluated against the 100 locked test diseases / 498 held-out pairs **exactly once**, per the protocol above. Full provenance and metrics: [ml/experiments/transe_stage_d_final_locked_test_c8997e9.json](ml/experiments/transe_stage_d_final_locked_test_c8997e9.json).

| | Hits@1 | Hits@3 | Hits@10 | MRR |
|---|---|---|---|---|
| Path baseline (bounded candidates) | 0.01004 | 0.04016 | 0.08635 | 0.03329 |
| Popularity baseline (full universe, *approximate*) | 0.0 | ~0.004 | ~0.014 | ~0.0062 |
| **Final TransE (full universe)** | **0.0020** | **0.0040** | **0.0161** | **0.0100** |

Popularity's values are marked approximate because this repo currently only has them recorded to that precision.

**Candidate-universe caveat (same one as above, restated for this table):** the path baseline ranks a bounded, per-disease discovered candidate set (0–500 candidates); popularity and TransE both rank the full 7,957-drug universe for every disease. All three share the same held-out pairs and metric formulas, but this is not the same ranking task, so no "TransE is N times better/worse than path" claim should be made from this table alone.

**Interpretation.** Final TransE did not outperform the existing path baseline on the locked test, and landed only modestly above — or broadly near — the simple non-learning baselines on several of these metrics. This does not mean the project has failed: it means a pure translational embedding model, evaluated on this split, is not yet a strong candidate-ranker on its own. It motivates testing a relation-aware graph neural network (R-GCN) next, since R-GCN can condition directly on PrimeKG's typed relational structure the way the path baseline already does, rather than compressing it into a single embedding geometry the way TransE does. This result does not establish clinical efficacy for any candidate, and should not be read as one.

### Final R-GCN result (locked test)

The frozen sampled R-GCN (`rgcn-wide`, selected on validation only, trained once on the final training graph for 3 epochs) was evaluated against the same 100 locked test diseases / 498 held-out pairs **exactly once**. Provenance and metrics: [`ml/experiments/rgcn_final_locked_test_ca9313b1.json`](ml/experiments/rgcn_final_locked_test_ca9313b1.json). Protocol, fixed before any R-GCN result existed: [`ml/RGCN_EVALUATION_PROTOCOL.md`](ml/RGCN_EVALUATION_PROTOCOL.md).

| | Hits@1 | Hits@3 | Hits@10 | MRR |
|---|---|---|---|---|
| Path baseline (bounded candidates) | 0.01004 | 0.04016 | 0.08635 | 0.03329 |
| Popularity baseline (full universe, *approximate*) | 0.0 | ~0.004 | ~0.014 | ~0.0062 |
| Final TransE (full universe) | 0.0020 | 0.0040 | 0.0161 | 0.0100 |
| **Final R-GCN (full universe)** | **0.0120** | **0.0281** | **0.0622** | **0.0334** |

**Candidate-universe caveat.** The path baseline ranks a bounded, per-disease discovered candidate set (0 to 500 candidates); popularity, TransE and R-GCN rank the full 7,957-drug universe. The rows share the same held-out pairs and metric formulas but are not the same ranking task, so no "N times better" claim between the path baseline and the others should be made from this table.

**Interpretation.** R-GCN scored above TransE on both MRR (0.0334 vs 0.0100) and Hits@10 (0.0622 vs 0.0161), so by the pre-registered rule it counts as an improvement over TransE on this split. The paired bootstrap in `docs/FINAL_RESULTS.md` §3 needs TransE's per-disease outcomes, which were not saved when TransE's locked test ran (only aggregate metrics were), and rerunning that evaluation was not authorised, so no significance interval is reported and the comparison with TransE rests on the point estimates alone, on 498 pairs from 100 diseases. Absolute performance is still weak: the true drug lands in the top 10 for about 6 in 100 held-out pairs. Against the path baseline, R-GCN's Hits@10 (0.0622) is below the path baseline's (0.0863) and its MRR is about equal (0.0334 vs 0.0333), but the path baseline ranks a smaller candidate set, so no ranking between them is claimed. This does not establish clinical efficacy for any candidate.

### Time-travel test

PrimeKG has no per-edge dates, so the test uses the snapshot's first release date (2022-04-25) as a cutoff and looks forward: among drug-disease pairs that the final R-GCN ranks in a disease's top 50 and that had no PubMed paper and no registered trial by that date, how often does one appear by 2026-11-28? It was pre-registered in [ml/TIME_TRAVEL_PROTOCOL.md](ml/TIME_TRAVEL_PROTOCOL.md) before any lookup, and covers 50 of the 100 locked-test diseases. Popularity (the same 50 highest-degree drugs for every disease) and random drug lists are the baselines.

| Ranker | New pairs (no prior evidence) | Later evidence | Hit rate |
|---|---|---|---|
| **R-GCN** | 2,003 | 38 | **1.9%** |
| Popularity | 2,099 | 27 | 1.3% |
| Random | 2,249 | 12 | 0.5% |

**Interpretation.** R-GCN's hit rate is higher than random's (difference +1.4 percentage points, 95% interval +0.5 to +2.4, disease-level paired bootstrap). Against popularity there is no evidence of a difference (+0.6 points, interval -0.3 to +1.6), so the test does not show that R-GCN finds more than a rule that simply picks well-connected drugs. Absolute rates are low: about 2 in 100 new pairs gain any later evidence. A hit is a co-mention in a PubMed title or abstract, or a registered trial. It is not evidence that the drug works, and none of this is a treatment suggestion.

**Caveats.** 3.9% of pairs could not be looked up on ClinicalTrials.gov (HTTP 400 on long chemical names), above the protocol's 2% line, and unevenly across rankers (random 181, R-GCN 60, popularity 50 of 2,500 each). They are excluded as pre-registered, and a labelled sensitivity analysis that keeps them gives the same conclusions. Two protocol amendments are logged: quoting trial query names (made before any result was analysed), and the extension to all 100 diseases below (made after the 50-disease result was known). Names are matched as written in PrimeKG, with no synonyms. Full tables, the sensitivity analysis and the errors are in [`docs/TIME_TRAVEL_RESULTS.md`](docs/TIME_TRAVEL_RESULTS.md).

**Extension to all 100 diseases (exploratory).** Because the 50-disease result could not separate R-GCN from popularity, the same test was run on all 100 locked-test diseases (Amendment 2 in the protocol). That choice was made after the first result was known, so the 100-disease analysis is labelled exploratory, and the pre-registered 50-disease result above stays the primary one. The 50 added diseases are also reported on their own, since they were not seen when the extension was decided.

| Ranker | New pairs (no prior evidence) | Later evidence | Hit rate |
|---|---|---|---|
| **R-GCN** | 4,042 | 78 | **1.9%** |
| Popularity | 4,168 | 62 | 1.5% |
| Random | 4,540 | 24 | 0.5% |

Over all 100 diseases, R-GCN's hit rate is higher than random's (difference +1.4 percentage points, 95% interval +0.8 to +2.0). Against popularity there is still no evidence of a difference (+0.4 points, interval -0.1 to +1.0). The 50 added diseases alone give the same picture (R-GCN 2.0%, popularity 1.7%, random 0.5%; versus popularity +0.3 points, interval -0.5 to +1.0). More data narrowed the popularity interval but did not move it off zero, so the test still does not show that R-GCN beats a popularity baseline. About 2.9% of pairs again failed to look up on ClinicalTrials.gov (HTTP 400, mostly random-baseline drugs), and the added diseases were queried two days after the original 50 (same PubMed window end). Details: [`docs/TIME_TRAVEL_RESULTS_100.md`](docs/TIME_TRAVEL_RESULTS_100.md).

## Data

### PrimeKG (real dataset, local only)

- **Dataset:** PrimeKG, the Precision Medicine Knowledge Graph.
- **Source:** Harvard Dataverse, https://doi.org/10.7910/DVN/IXA7BM (persistent identifier `doi:10.7910/DVN/IXA7BM`).
- **File used:** `kg.csv`, the edge file. It holds 8,100,498 edges over 129,375 nodes.
- **Retrieved:** 5 October 2026.
- **SHA-256 (of `kg.csv`, 981,751,236 bytes):** `0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69`. Computed read-only (verified not to modify the file or its mtime); see `repurposemap.adapters.primekg.compute_file_fingerprint`. Recorded here, and in each benchmark result artifact, so a result can be tied to the exact bytes it was computed from.
- **Dataverse release:** `kg.csv` (datafile 6180620) is present, with the same MD5 (`aac8191d4fbc5bf09cdf8c3c78b4e75f`), in dataset versions 1.0 (released 2022-04-25), 2.0 (2022-04-28) and 2.1 (2022-05-02). The local file's MD5 matches Dataverse's, checked on 2026-10-26. Details and the raw API output: [ml/provenance/primekg_provenance.json](ml/provenance/primekg_provenance.json), produced by `ml/scripts/fetch_primekg_provenance.py`.
- **Snapshot/build date:** unknown. Dataverse reports release times, not when the graph was built, and the dataset record was created on 2021-07-12, so the content may predate the first release. It is recorded as `null`, and none of the release, create or download dates is used in its place. The 2022-04-25 first-release time is the cutoff used for the time-travel test: a release date, not a rebuilt past.
- **Not the same as the retrieval date:** 2026-10-05 above is when this copy was downloaded. The in-code `PrimeKGFingerprint.release_version` / `snapshot_build_date` stay `None` on purpose; they are hashed into every export fingerprint, so filling them would invalidate the recorded TransE result.
- **Dataset terms:** not yet verified. The PrimeKG GitHub README says the code is MIT licensed, but dataset use is governed by separate terms. It also says each of the 20 integrated resources has its own license. Check those terms before redistributing any PrimeKG data.
- **Citation:** Chandak P, Huang K, Zitnik M. Building a knowledge graph to enable precision medicine. *Scientific Data* 10, 67 (2023). https://doi.org/10.1038/s41597-023-01960-3

Local-only status:

- The raw `kg.csv` is **local-only**. Place it at `data/raw/primekg/kg.csv`. The CLI reads it from there by default, or from `--csv PATH`.
- `data/raw/` is listed in `.gitignore`, so the raw file is not committed.
- No PrimeKG rows are committed to this repository.

### Test fixture (synthetic)

- **`ml/tests/fixtures/primekg_mini.csv`** is a **fully synthetic** 15-row file. It has PrimeKG's real 12-column schema, node types and relation labels. Its names and identifiers are invented (`DEMO ...`, `DEMO-...`), and its node indices are invented too. No real PrimeKG row is copied.
- The tests use this fixture so they do not need the 936 MB raw file.

### Synthetic demo graph

- **`data/sample/synthetic_demo_graph.csv`** is **synthetic demo data**: 15 entities and 23 relationships. Every entity name starts with `DEMO`. The entities and relationships are invented to exercise the code. They are **not** real biology and must not be cited as facts.

## Setup

Requires Python 3.12. Run these commands from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The dependencies are pandas and networkx. pytest is a development dependency.

## Run the tests

```bash
python -m pytest
```

The tests use the synthetic sample and the small PrimeKG fixture. They run in about a second.

## Run the CLI

The CLI reads the synthetic demo graph by default. Add `--source primekg` to read PrimeKG. Add `--csv PATH` to read a different edge file.

```bash
# synthetic demo (default)
python -m repurposemap stats
python -m repurposemap search --query "drug"
python -m repurposemap paths --source-name "DEMO Drug Alpha" --target-name "DEMO Disease Zeta"

# real PrimeKG (needs data/raw/primekg/kg.csv)
python -m repurposemap stats --source primekg
python -m repurposemap search --source primekg --query "sildenafil"
python -m repurposemap search --source primekg --query "metformin" --max-results 5
python -m repurposemap paths --source primekg --source-name "sildenafil" --target-name "pulmonary arterial hypertension"
python -m repurposemap paths --source primekg --source-id 14937 --target-id 38436 --max-path-length 2

# path quality: raw shortest paths next to quality-ranked paths
python -m repurposemap explain-paths --source primekg --source-name "sildenafil" --target-id 38436

# drug-ranking baseline (research hypothesis ranking, not a treatment recommendation)
python -m repurposemap rank-drugs --source primekg --disease "pulmonary arterial hypertension" --top-k 10

# disease-based evaluation, with a random-order baseline for comparison (not a benchmark)
python -m repurposemap evaluate-baseline --source primekg --test-diseases 20 --seed 42
```

The scoring commands (`explain-paths`, `rank-drugs`, `evaluate-baseline`) need `--source primekg`. Their relation policy is written for PrimeKG. Full options and the formulas are in [ml/README.md](ml/README.md).

Options:

- `--source {sample,primekg}`: which dataset to load. Default `sample`.
- `--csv PATH`: the edge file to load. Defaults: `data/sample/synthetic_demo_graph.csv` or `data/raw/primekg/kg.csv`.
- `search --query TEXT` and `search --max-results N` (default 10).
- `paths` takes each endpoint either as `--source-name` / `--target-name`, or as `--source-id` / `--target-id`. Exactly one is required for each endpoint.
- `paths --max-path-length N` (default 4 hops), `--max-results N` (default 10 paths), and `--time-limit SECONDS` (default 20).

The `paths` options `--source` and `--target` now name the endpoints as `--source-name` and `--target-name`. `--source` selects the dataset.

### Name ambiguity

Several PrimeKG entities share a name. The fixture has two entities named `DEMO Compound Pi`, a drug and an exposure, so the same ambiguity can be reproduced on the test data. A name that matches more than one entity is an error. The error lists each candidate with its ID, so you can choose by ID:

```
error: source name 'DEMO Compound Pi' matches 2 entities. Use --source-id:
  id=105  DEMO Compound Pi (drug, external_id=DEMO-DRUG-PI)
  id=106  DEMO Compound Pi (exposure, external_id=DEMO-EXP-PI)
```

The CLI never picks one of several candidates silently.

## Node identity

- **Graph key:** PrimeKG's node index, written as a string such as `"14937"`. It is unique for each node in the file.
- **Why not the source ID:** PrimeKG's `*_id` values are not unique. Some are shared across node types, and some gene IDs are shared within a type. The index is the only reliable unique key in the file.
- **Attributes on each node:** `name`, `node_type`, `external_id` (PrimeKG's `*_id`, such as a DrugBank ID for a drug) and `provenance` (PrimeKG's `*_source`, such as `DrugBank`).
- **Search** returns the ID, name, type, and external ID.
- **Path output** shows names. The header shows each endpoint's ID when its name is not unique.

The synthetic sample has no IDs, so its node key is its name.

## Relation direction

Edges keep the direction stored in the file. The adapter does not add reverse edges, and it does not assume that a relation is symmetric. In the full file, every relation is listed in both directions, so the stored direction and the reverse edge are both present. The adapter keeps whatever the file contains.

Each edge carries `relation` and `display_relation`. Edges between one node pair are kept separately when they have different relations or labels. For example, the fixture's `DEMO Compound Pi` and `DEMO Protein Rho` are linked by both a `carrier` and a `target` edge.

## Path-search limits

Path search is bounded. It does not enumerate every path in PrimeKG.

- It returns paths **shortest first**. Within one length, the order follows the file and is deterministic.
- It stops as soon as `--max-results` paths are found.
- It never walks more than `--max-path-length` hops (default 4).
- It stops at a time limit (`--time-limit`, default 20 seconds) or an edge-check budget. When it stops early it says so. An empty result with "stopped early" does **not** mean that no path exists.
- It does not rank paths by biological relevance.

## Performance on the full PrimeKG file

Measured on this machine, an 8-core Mac with 8 GB RAM. Three full loads were timed, and the values below are the ranges seen:

- Load: about 75 to 125 seconds, from the start of the process to the finished graph. Peak memory footprint: 5.2 to 6.3 GB.
- Entity search by name: about 150 to 170 milliseconds.
- Bounded path query: under 0.3 seconds for the queries tested.

The full graph is held in memory by NetworkX. The machine needs roughly 6 GB free to load it, so close other large applications first.

## Troubleshooting

**`No module named repurposemap`.** The editable install did not take effect. This happened on macOS when the repository sat in an iCloud-synced folder such as `~/Desktop`. macOS marked the `.pth` file hidden, and Python ignores hidden `.pth` files. Two options:

- Create the virtual environment outside the synced folder, for example `python3.12 -m venv ~/.venvs/repurposemap`, then reinstall with `pip install -e ".[dev]"`.
- Run the CLI without installing, from the repository root: `PYTHONPATH=ml/src python -m repurposemap stats`.

Tests do not need either fix. `pyproject.toml` sets `pythonpath = ["ml/src"]` for pytest.

## Repository layout

```
RepurposeMap/
├── pyproject.toml          # package metadata, dependencies, pytest settings
├── README.md
├── API.md                  # FastAPI / OpenAPI / TypeScript client boundary
├── DEMO.md                 # local run instructions + deployment-readiness notes
├── V1_RELEASE_CHECKLIST.md # honest per-feature status against PLAN.md
├── openapi.json             # exported OpenAPI schema (generated, committed)
├── docs/
│   ├── ARCHITECTURE.md     # full-stack layer breakdown
│   ├── DEPLOYMENT.md       # split-deployment + serving-strategy notes
│   ├── DEMO_SCRIPT.md      # live walkthrough script, current state only
│   └── FINAL_RELEASE_CHECKLIST.md  # exact post-R-GCN-checkpoint sequence
├── scripts/
│   └── smoke_test.sh       # post-deploy/post-start health+CORS+honesty checks
├── data/
│   ├── raw/                # real datasets such as PrimeKG (gitignored)
│   └── sample/             # synthetic demo data (committed)
├── web/
│   ├── app/                 # React research workspace (Vite)
│   └── client/              # generated TypeScript client + hand-written wrapper
└── ml/
    ├── README.md           # graph exploration, scoring, and evaluation details
    ├── experiments/         # versioned JSON result/profile artifacts
    ├── kaggle/               # Kaggle-side TransE training runner
    ├── scripts/              # export_openapi.py and other one-off scripts
    ├── src/repurposemap/   # Python package
    │   ├── cli.py          # command-line interface
    │   ├── adapters/       # source-specific parsing (PrimeKG)
    │   ├── graph/          # generic loader, stats, search, bounded paths
    │   ├── scoring/        # relation policy, hub penalty, path-quality score
    │   ├── ranking/        # drug-ranking baseline
    │   ├── evaluation/     # held-out indication harness, metrics, TransE evaluation
    │   ├── embeddings/      # TransE model, training, export, locked-test manifest
    │   ├── api/             # FastAPI app, Pydantic schemas, routes
    │   └── serving/         # precomputed ranking bundle schema, loader, offline exporter
    └── tests/              # pytest suite, fixtures and small test graphs

data/
├── raw/                    # large raw datasets (PrimeKG), gitignored, never committed
└── serving/                # precomputed CandidateRankingBundle files, one per disease (empty today)
```

## Reproducibility

Run from the repository root (see "Setup" above for the virtualenv).

```bash
# tests
python -m pytest

# graph exploration
python -m repurposemap stats --source primekg
python -m repurposemap search --source primekg --query "sildenafil"

# path baseline evaluation (disease-based, with random/popularity baselines)
python -m repurposemap evaluate-baseline --source primekg --test-diseases 100 --seed 42 \
  --artifact ml/experiments/my_run.json

# TransE Stage D export (triples + validation-only package; see ml/README.md and
# ml/src/repurposemap/embeddings/export.py for the locked-test manifest split)
# needs the "ml" extra (torch) in addition to "dev": pip install -e ".[dev,ml]"
python -m repurposemap transe-export --help

# API startup
pip install -e ".[api]"
uvicorn repurposemap.api.app:app --reload

# OpenAPI export
PYTHONPATH=ml/src python ml/scripts/export_openapi.py

# TypeScript client generation
cd web/client && npm install && npm run generate && npm run typecheck
```

Experiment artifacts (dataset provenance, git commit, config, metrics, runtime) live in `ml/experiments/`, written via `evaluate-baseline --artifact PATH` or the TransE Stage D profiling script. They are versioned JSON, not raw data or checkpoints.

## Scientific scope

RepurposeMap generates research hypotheses for expert review. It does not prescribe drugs, recommend doses, or claim clinical efficacy for any candidate. Live evidence and safety lookups (PubMed, ClinicalTrials.gov, DailyMed, openFDA) surface research context for a reviewer, not a clinical verdict.

## Roadmap

1. Relational graph neural network (R-GCN) for drug-disease link prediction, motivated by the final TransE result above — selected on training/validation only, never on the now-spent locked test. **Done** — final training and the one locked-test evaluation are complete; see "Final R-GCN result (locked test)" above and [docs/FINAL_RESULTS.md](docs/FINAL_RESULTS.md).
2. Supporting evidence from PubMed, ClinicalTrials.gov, DailyMed and openFDA. **Done** — see "Evidence and safety domain" in "Project status" and [API.md](API.md#evidencesafety-domain).
3. Drug safety information. **Done** — the same evidence domain above surfaces openFDA/DailyMed label warnings and contraindications.
4. React research workspace, built against the generated TypeScript client in `web/client/`. **Done** — see `web/app`.
5. Not yet started: a background-job layer (Redis + RQ) and a database (Postgres) to move evidence lookups off the request path; exporting a real model's approved ranking output into `data/serving/` via `repurposemap.serving.export_rankings` (the mechanism for this now exists end-to-end, see [API.md](API.md); only the data step remains, blocked on a trained and locked-test-evaluated model). **Partially done**: a one-click Markdown evidence-brief export exists in `EvidenceView` today; no other export format is planned ahead of a real model existing.
