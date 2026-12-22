<div align="center">

# RepurposeMap

**Explainable drug-repurposing research with knowledge graphs**

[![CI](https://github.com/Shivaan2007/RepurposeMap/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Shivaan2007/RepurposeMap/actions/workflows/ci.yml)

[**Live demo**](https://repurposemap.vercel.app) · [Results](#2-results) · [Architecture](#architecture) · [Graph](#the-graph-behind-a-ranking) · [Case studies](#4-case-studies) · [Documentation](#documentation)

</div>

RepurposeMap ranks existing drugs for a disease with a relational graph model trained on [PrimeKG](https://doi.org/10.1038/s41597-023-01960-3), then sets each ranking beside the graph paths that connect drug to disease and live literature, trial and label records.

> [!IMPORTANT]
> Research decision-support prototype. Not medical advice or a clinical treatment recommendation.

![Ranked drug candidates for breast cancer, with Gefitinib selected: model scores, explanation-path counts and Open Targets clinical stage](docs/screenshots/03-ranked-candidates.png)

### The graph behind a ranking

![Network graph: ten ranked drugs around the outside connect through 33 proteins to breast cancer at the centre. The path from Gefitinib through EGFR is highlighted](docs/figures/breast-cancer-graph.svg)

Every explanation path served for breast cancer: 10 ranked drugs, 33 proteins and 61 PrimeKG relations. The highlighted path reads *Gefitinib targets EGFR, which is associated with breast cancer*. A connection is a research signal, not evidence that a drug works.

### At a glance

| Part | Summary |
|---|---|
| **Graph** | PrimeKG: 129,375 nodes, 8,100,498 stored edges, 7,957 candidate drugs |
| **Model** | 2-layer R-GCN with a DistMult decoder, compared with TransE and three non-learned baselines |
| **Test** | 100 diseases with every listed indication held out (498 pairs), evaluated once |
| **Result** | R-GCN Hits@10 **0.062** and MRR **0.033**, against 0.016 and 0.010 for TransE. Weak in absolute terms |
| **Served** | Precomputed top-10 rankings for 105 diseases, plus live evidence for any drug and disease |

### Contents

| Section | What you will find |
|---|---|
| [1. Overview](#1-overview) | [Why it exists](#why-it-exists) · [Workflow](#workflow) · [Screenshots](#screenshots) · [What sets it apart](#what-sets-it-apart) |
| [2. Results](#2-results) | [Locked test](#locked-test) · [Later evidence](#later-evidence) · [Evaluation method](#evaluation-method) |
| [3. How it works](#3-how-it-works) | [Architecture](#architecture) · [Models](#models) · [Explainability](#explainability) · [Evidence sources](#evidence-sources) |
| [4. Case studies](#4-case-studies) | Three masked known treatments |
| [5. Limitations](#5-limitations) | What the results and the app cannot tell you |
| [6. Getting started](#6-getting-started) | [Run it locally](#run-it-locally) · [Tests](#tests) · [API](#api) · [Deployment](#deployment) |
| [7. Reference](#7-reference) | [Reproducibility](#reproducibility) · [Tech stack](#tech-stack) · [Repository structure](#repository-structure) · [Documentation](#documentation) · [Citation](#citation-and-data-sources) |

---

## 1. Overview

### Why it exists

Drug repurposing looks for new uses for existing drugs. A knowledge graph lets a model score every drug against a disease, but a score alone gives a researcher little to work with.

| A researcher also asks | Where RepurposeMap answers |
|---|---|
| **How is this drug connected to the disease?** | Explanation paths through named proteins and relations |
| **What is already known?** | Live papers, registered trials and drug labels |
| **Where did the number come from?** | A provenance page, and a published test of the model |

The answers stay separate, so a prediction is never presented as evidence.

### Workflow

```mermaid
flowchart LR
    A[Disease] --> B[Ranked<br/>candidates]
    B --> C[Explanation<br/>paths]
    C --> D[Targets and<br/>pathways]
    D --> E[Literature, trials<br/>and labels]
    E --> F[Candidate<br/>comparison]
    F --> G[Research<br/>brief]
    classDef data fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef model fill:#fbe9e1,stroke:#c1440e,color:#4a1a05
    classDef out fill:#e6f2ea,stroke:#3b7a57,color:#16351f
    class A data
    class B,C model
    class D,E,F,G out
```

| Step | What you do | What you get |
|:---:|---|---|
| **1** | Select a disease | 105 have a ranking. Any other says so, and still offers gene and evidence lookups |
| **2** | Inspect the candidates | Raw model scores and each drug's clinical stage for that disease |
| **3** | Open a candidate | Its paths through genes and proteins, with a Reactome figure where one exists |
| **4** | Review its targets | Tractability, tissue expression and prioritisation factors |
| **5** | Look up evidence | Four sources, each reporting whether it answered |
| **6** | Compare | Two to four candidates side by side. The table never picks a winner |
| **7** | Save notes | A notebook stored in your browser |
| **8** | Export a brief | Markdown, with limitations and provenance included |

### Screenshots

| Explanation paths | Live evidence |
|:---:|:---:|
| ![Three explanation paths from Gefitinib to breast cancer, through EGFR, ORM1, GSDMB and RAPH1](docs/screenshots/12-explanation-paths.png) | ![Evidence page for Gefitinib and breast cancer with per-source status, papers, trials and label records](docs/screenshots/04-evidence-lookup.png) |
| **Candidate comparison** | **Research brief** |
| ![Gefitinib and Trabectedin compared on ranking, biology and evidence](docs/screenshots/05-compare.png) | ![Research brief preview with Markdown download](docs/screenshots/06-research-brief.png) |

<sub>Captured from the live site on 21 December 2026. The API runs on a free tier that sleeps when idle, so the first request can take 30 to 60 seconds.</sub>

### What sets it apart

- **The test was fixed in advance.** Model selection, metrics and the rule for claiming an improvement were written down before the R-GCN result existed.
- **Whole diseases are held out**, not single edges, so the model never trains on a listed indication of a test disease.
- **Missing is shown as missing.** No ranking, no path, a failed source and an unrecorded provenance field each have their own visible state.
- **Unfavourable results are reported**, including a follow-up test in which the model did not separate from a popularity baseline.

---

## 2. Results

### Locked test

100 held-out diseases, 498 drug-disease pairs, filtered ranking.

| Ranker | Candidates ranked | Hits@1 | Hits@3 | Hits@10 | MRR | Macro AP | Micro AP |
|---|---|---:|---:|---:|---:|---:|---:|
| **R-GCN (final)** | all 7,957 drugs | **0.0120** | **0.0281** | **0.0622** | **0.0334** | **0.0332** | **0.0320** |
| TransE | all 7,957 drugs | 0.0020 | 0.0040 | 0.0161 | 0.0100 | 0.0141 | 0.0031 |
| Popularity (graph degree) | all 7,957 drugs | 0.0 | ≈0.004 | ≈0.014 | ≈0.0062 | – | – |
| Path baseline † | bounded, 0 to 500 | 0.0100 | 0.0402 | 0.0863 | 0.0333 | – | – |
| Random order † | same bounded set | 0.0 | 0.0020 | 0.0060 | 0.0048 | – | – |

<sub>Bold marks the final model, not the best value in each column. – means not computed. Popularity is recorded only to approximate precision.</sub>

> [!NOTE]
> † **These two rows are a different task.** The path baseline ranks only the drugs its search reaches for each disease, and the random row shuffles that same list. The other three rank every drug. The pairs and metric formulas match, but the candidate sets do not, so no ordering between the two groups is claimed.

| Finding | Detail |
|---|---|
| **Higher than TransE** | R-GCN scored higher on both MRR and Hits@10, which meets the improvement rule fixed in advance |
| **Weak in absolute terms** | The true drug reaches the top 10 for about 6 in 100 held-out pairs |
| **Not shown to beat the path baseline** | That baseline has a higher Hits@10 and about equal MRR, on its smaller candidate set |
| **No significance interval against TransE** | The planned paired bootstrap needs per-disease TransE outcomes, which were not saved, and the locked test was not re-run to get them |

### Later evidence

A second, pre-registered test took top-50 pairs with no PubMed paper or registered trial before PrimeKG's release on 25 April 2022, and checked whether any appeared by 28 November 2026.

| Ranker | New pairs | Later evidence | Rate |
|---|---:|---:|---:|
| R-GCN | 2,003 | 38 | 1.9% |
| Popularity | 2,099 | 27 | 1.3% |
| Random | 2,249 | 12 | 0.5% |

R-GCN's rate is higher than random (+1.4 points, 95% interval +0.5 to +2.4). **There is no evidence of a difference from popularity** (+0.6 points, interval −0.3 to +1.6). An exploratory extension to all 100 test diseases gave the same picture. A hit is a co-mention or a registered trial, not proof that a drug works.

Full write-ups: [final results](docs/FINAL_RESULTS.md) · [time-travel test](docs/TIME_TRAVEL_RESULTS.md) · [100-disease extension](docs/TIME_TRAVEL_RESULTS_100.md)

### Evaluation method

```mermaid
flowchart LR
    K[PrimeKG] --> S{Split by<br/>disease}
    S --> T[Training graph]
    S --> V[Validation<br/>diseases]
    S --> L[100 locked<br/>test diseases]
    T --> M[3 configurations]
    V --> M
    M --> W[Winner frozen and<br/>trained once]
    W --> X[Evaluated once]
    L --> X
    classDef data fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef model fill:#fbe9e1,stroke:#c1440e,color:#4a1a05
    classDef out fill:#e6f2ea,stroke:#3b7a57,color:#16351f
    class K,S,T,V,L data
    class M,W model
    class X out
```

- **Disease-level split.** All `indication` edges of a test disease are removed together. Its other relations stay visible, including genes, phenotypes, and off-label and contraindication links.
- **Leakage checks fail loudly.** Held-out pairs are checked in both directions, because PrimeKG stores `drug → disease` and `disease → drug` separately.
- **Selection on validation only.** Three R-GCN configurations were compared by validation MRR, with fixed tie-breaks.
- **One locked-test run per model.** An eligibility gate in code checks the checkpoint and test-set fingerprints before scoring.
- **No retuning afterwards.** The result was reported as it came out.

Protocols: [R-GCN evaluation](ml/RGCN_EVALUATION_PROTOCOL.md) · [time-travel test](ml/TIME_TRAVEL_PROTOCOL.md)

---

## 3. How it works

### Architecture

Training runs offline. The deployed API loads no graph, checkpoint or GPU library: it serves validated ranking files and queries biomedical sources on request.

```mermaid
flowchart LR
    P[PrimeKG] --> G[Leakage-safe<br/>training graph]
    G --> R[R-GCN, TransE<br/>and baselines]
    R --> Q[Locked-test<br/>evaluation]
    R -->|R-GCN only| B[Rankings and<br/>explanation paths]
    B -->|105 JSON files| F[FastAPI<br/>on Render]
    Q -->|experiment records| F
    E[PubMed · ClinicalTrials.gov<br/>openFDA · DailyMed<br/>Open Targets] -->|live lookups| F
    F -->|typed client| U[React + Vite<br/>on Vercel]
    X[Reactome] -->|pathway figures| U
    classDef data fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef model fill:#fbe9e1,stroke:#c1440e,color:#4a1a05
    classDef out fill:#e6f2ea,stroke:#3b7a57,color:#16351f
    class P,G,E,X data
    class R,Q,B model
    class F,U out
```

The Pydantic models define the API contract. The OpenAPI schema and TypeScript types are generated from them, so frontend and backend share one definition. More in [ARCHITECTURE.md](docs/ARCHITECTURE.md) and [API.md](API.md).

### Models

| Component | Design |
|---|---|
| **Graph** | PrimeKG edges typed by 33 relation and label pairs. PrimeKG's own node index is the key, because its source IDs are not unique |
| **R-GCN encoder** | 2 layers, 128 hidden units, 8 shared bases (basis decomposition), sampled neighbours (15, then 10) |
| **Inverse edges** | Added for message passing only. They never reach the decoder, negative sampling or evaluation |
| **Decoder** | DistMult, scoring the `indication` relation for every drug |
| **Final training** | Margin ranking loss, 4 negatives per positive, 3 epochs, seed 42 |
| **TransE** | 128 dimensions, same data export and locked test. It tests whether relational message passing adds anything over a simple embedding |
| **Path baseline** | Hand-weighted path quality, with penalties for hub nodes and drugs with many targets |

Scoring rules, formulas and hub analysis are in [ml/README.md](ml/README.md).

### Explainability

Each served path runs 2 or 3 hops from drug to disease, naming every entity and relation. This is a real one from the breast cancer ranking:

```mermaid
flowchart LR
    A([Gefitinib]) -->|target| B[EGFR]
    B -->|associated with| C([breast cancer])
    classDef data fill:#e8eef7,stroke:#4a6fa5,color:#1b2a41
    classDef model fill:#fbe9e1,stroke:#c1440e,color:#4a1a05
    classDef out fill:#e6f2ea,stroke:#3b7a57,color:#16351f
    class A model
    class B data
    class C out
```

- **Known answers are hidden.** Direct drug-disease edges are removed first, so an existing indication is never offered as its own explanation.
- **Misleading routes are dropped**, such as a drug's side effect that matches a disease symptom.
- **Up to three paths** are kept per candidate, ordered by a transparent quality heuristic.

> [!NOTE]
> **Paths are found after ranking, by a separate search.** They show how the graph connects a drug to a disease, not how the R-GCN reached its score. 70 of the 105 rankings include paths; the rest have scores only.

### Evidence sources

The model's ranking and the external evidence are kept apart. Evidence never changes a rank or a score.

| Source | What it adds | What it does not mean |
|---|---|---|
| **PubMed** | Papers matching the drug and disease names | A matching paper is not proof of efficacy |
| **ClinicalTrials.gov** | Registered trials with status and phase | A registered trial is not a successful one |
| **openFDA, DailyMed** | Label records, boxed warnings and contraindications | A label describes approved use, not this hypothesis |
| **Open Targets** | Disease genes, drug mechanisms, clinical stage, target profiles | An association score is not a treatment effect |
| **Reactome** | Curated pathway figures | A drug's place in a pathway is not a benefit |

Lookups run when requested. If one source fails, the others still return and the failure is shown, never reported as zero results.

---

## 4. Case studies

Each study takes a drug that PrimeKG already lists for the disease, removes that link from the graph, re-encodes, and checks where the model ranks it among 7,957 drugs. Diseases were chosen by a [fixed rule](scripts/pick_case_studies.py) that never looks at model output.

| Disease | Known drug | Rank with link hidden | Evidence returned (21 Dec 2026) |
|---|---|---:|---|
| [Breast neoplasm](case_studies/disease-35771.json) | Doxorubicin | **20** | 5 papers, 5 trials, 10 label records |
| [Hereditary breast carcinoma](case_studies/disease-28347.json) | Bevacizumab | **151** | 0 papers, 1 trial, 10 label records |
| [Breast cancer](case_studies/disease-36691.json) | Bevacizumab | **190** | 5 papers, 5 trials, 10 label records |

- **Outcome.** None of the three reached the top 10. Doxorubicin came closest.
- **Explanation.** The saved studies record rank only. No explanation paths were stored for these pairs.
- **Evidence.** Lookups return at most 5 papers, 5 trials and 10 label records, so these counts are not totals.
- **Limitation.** The link was hidden at inference, but the weights had been trained with it. That is weaker than retraining without it. Three related breast diseases are anecdotes, not validation.

---

## 5. Limitations

**Of the model and its test**

| Limitation | What it means |
|---|---|
| **No clinical validation** | Rankings are hypotheses, and no clinician has reviewed them. |
| **Low accuracy** | Most held-out treatments are not in the model's top 10. |
| **Partial treatment signal in the test** | Off-label and contraindication links to test diseases remain in training, so the model sees some drug-disease information beyond pure biology. |
| **A fixed snapshot** | The graph is one PrimeKG release whose build date is unknown. Newer biology is absent. |

**Of the app**

| Limitation | What it means |
|---|---|
| **Known treatments are not filtered out** | A served list can include drugs already used for the disease. |
| **Limited coverage** | Rankings exist for 105 diseases, are precomputed, and stop at the top 10. |
| **Keyword evidence search** | Results depend on the exact drug and disease names, and an empty result does not mean no evidence exists. |
| **External services** | Evidence depends on third-party APIs being available, and lookups are not cached. |
| **Incomplete provenance** | Served rankings do not record a source commit or model version. |

---

## 6. Getting started

### Run it locally

**You need** Python 3.12+ and Node.js 22. No API keys, GPU or PrimeKG download are required, because the rankings are in the repository.

**1. Backend**, from the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[api,dev]"
uvicorn repurposemap.api.app:app --reload
```

**2. Frontend**, in a second terminal:

```bash
(cd web/client && npm ci)
cd web/app
npm ci
npm run dev
```

Open the address Vite prints. The dev server forwards API calls to the backend on port 8000.

<details>
<summary><b>Environment variables (none needed locally)</b></summary>

| Variable | Used by | Needed locally? |
|---|---|---|
| `REPURPOSEMAP_CORS_ORIGINS` | Backend: comma-separated allowed origins | No |
| `VITE_API_BASE_URL` | Frontend build: API address | No |
| `VITE_PLAUSIBLE_DOMAIN` | Frontend build: optional page analytics, off by default | No |

</details>

<details>
<summary><b>Explore the graph from the command line</b></summary>

To explore the graph from the command line, start with the bundled synthetic sample:

```bash
python -m repurposemap paths --source-name "DEMO Drug Alpha" --target-name "DEMO Disease Zeta"
```

Working with the real graph needs PrimeKG's `kg.csv` and about 6 GB of free memory. See the [command-line guide](docs/CLI.md).

</details>

### Tests

| Check, 21 December 2026 | Result |
|---|---|
| Backend, as CI runs it (no PyTorch) | 713 passed, 17 skipped |
| Backend with PyTorch (`pip install -e ".[api,dev,ml]"`) | 924 passed, 2 skipped |
| Frontend | 59 passed |
| API client | 2 passed |
| TypeScript and production build | Pass |
| OpenAPI schema and generated types | Match the code |

[GitHub Actions](.github/workflows/ci.yml) runs the tests, lint and production build on every pull request and every push to `main`.

<details>
<summary><b>Test commands</b></summary>

```bash
python -m pytest                  # backend, from the repository root
(cd web/client && npm test)       # API client
(cd web/app && npm test)          # frontend
(cd web/app && npm run build)     # TypeScript check and production build
```

</details>

### API

List the diseases with a ranking:

```bash
curl https://repurposemap-api.onrender.com/api/v1/rank/diseases
```

Get the top candidates for one:

```bash
curl -X POST https://repurposemap-api.onrender.com/api/v1/rank \
  -H "Content-Type: application/json" \
  -d '{"disease_name": "breast cancer", "top_k": 3}'
```

A disease without a ranking returns `"model_status": "not_available"` and no candidates. Every endpoint is in the [interactive docs](https://repurposemap-api.onrender.com/docs).

### Deployment

| Part | Host | Address |
|---|---|---|
| Frontend | Vercel | [repurposemap.vercel.app](https://repurposemap.vercel.app) |
| API | Render, free tier | [repurposemap-api.onrender.com](https://repurposemap-api.onrender.com/health) |

Both deploy from `main`. Configuration is in [`render.yaml`](render.yaml) and [`web/app/vercel.json`](web/app/vercel.json), with steps in the [deploy runbook](docs/DEPLOY_RUNBOOK.md).

---

## 7. Reference

### Reproducibility

Results trace back to the exact data, code and model that produced them.

| Item | Record |
|---|---|
| **Dataset** | PrimeKG `kg.csv`, [doi:10.7910/DVN/IXA7BM](https://doi.org/10.7910/DVN/IXA7BM), retrieved 5 October 2026 ([details](ml/DATA_PROVENANCE.md)) |
| **Evaluation protocol** | [`RGCN_EVALUATION_PROTOCOL.md`](ml/RGCN_EVALUATION_PROTOCOL.md) |
| **R-GCN selection** | [`rgcn_sampled_validation_search_0f23fe3.json`](ml/experiments/rgcn_sampled_validation_search_0f23fe3.json) |
| **R-GCN locked test** | [`rgcn_final_locked_test_ca9313b1.json`](ml/experiments/rgcn_final_locked_test_ca9313b1.json), with [per-pair ranks](ml/results/rgcn_final_locked_test_ca9313b1_per_disease.json) |
| **TransE locked test** | [`transe_stage_d_final_locked_test_c8997e9.json`](ml/experiments/transe_stage_d_final_locked_test_c8997e9.json) |

<details>
<summary><b>Hashes and source commit</b></summary>

| Item | SHA-256 or commit |
|---|---|
| PrimeKG `kg.csv` | `0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69` |
| Evaluated checkpoint | `ca9313b1aaa4666c11c09b75063735b741efcfcdef67a5abf8c3b9ac14e1d35f` |
| Training source commit | `0f23fe3631e276f36a8ba1e481da2beb634b6ccf` |

</details>

The evaluated checkpoint is a copy of the trained one with a single metadata field restored and the weights unchanged; [final results](docs/FINAL_RESULTS.md) explains why. The checkpoint and raw PrimeKG data are not in the repository, so reproducing the metrics means retraining. The app's Provenance page shows the artifact behind each ranking and marks unrecorded fields "Not recorded".

### Tech stack

| Area | Tools |
|---|---|
| **ML and data** | Python, PyTorch, NetworkX, pandas, NumPy |
| **Backend** | FastAPI, Pydantic, Uvicorn, OpenAPI |
| **Frontend** | React, TypeScript, Vite, hand-written CSS |
| **Testing** | pytest, Vitest, Ruff, GitHub Actions |
| **Compute and hosting** | Kaggle and Google Colab GPUs, Render, Vercel |

### Repository structure

```text
RepurposeMap/
├── ml/
│   ├── src/repurposemap/   # graph, models, evaluation, evidence, API
│   ├── experiments/        # versioned experiment records
│   ├── results/            # per-pair and time-travel results
│   └── tests/
├── web/
│   ├── app/                # React research workspace
│   └── client/             # typed API client, generated from OpenAPI
├── data/
│   ├── serving/            # 105 precomputed ranking files
│   └── sample/             # synthetic demo graph
├── case_studies/           # masked case-study results
├── docs/                   # results, architecture, runbooks, screenshots
└── scripts/                # release, case-study and smoke-test tools
```

### Documentation

| Topic | Where |
|---|---|
| Results and interpretation | [FINAL_RESULTS.md](docs/FINAL_RESULTS.md) |
| Scoring, baselines and evaluation method | [ml/README.md](ml/README.md) |
| System design | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| API contract | [API.md](API.md) |
| Command line and PrimeKG setup | [CLI.md](docs/CLI.md) |
| Guided demo | [DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) |

### Possible extensions

The project is complete as it stands. Optional ideas for a second version are broader disease-name matching, cached evidence refresh, gene- and variant-level exploration, and further graph models.

### Citation and data sources

The knowledge graph is PrimeKG:

> Chandak P, Huang K, Zitnik M. Building a knowledge graph to enable precision medicine. *Scientific Data* 10, 67 (2023). https://doi.org/10.1038/s41597-023-01960-3

Model methods: [R-GCN](https://arxiv.org/abs/1703.06103) (Schlichtkrull et al.), [DistMult](https://arxiv.org/abs/1412.6575) (Yang et al.) and [TransE](https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data) (Bordes et al.).

Evidence comes from PubMed, ClinicalTrials.gov, openFDA, DailyMed and Open Targets. Reactome diagrams are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). PrimeKG and the resources it integrates carry their own terms; check them before redistributing any data.

---

<div align="center">

**Research use only**

RepurposeMap is for research and educational decision support. It does not prescribe drugs, diagnose disease, establish clinical efficacy or replace professional medical judgment.

</div>
