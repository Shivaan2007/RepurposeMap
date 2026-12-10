# Portfolio summary

A concise, honest summary for a resume/portfolio context, as of 2026-11-28. Every number comes from
[`docs/FINAL_RESULTS.md`](FINAL_RESULTS.md) and `README.md`; if either changes, update this rather than letting it drift.
Live demo: https://repurposemap.vercel.app

## Project summary

RepurposeMap is an explainable drug-repurposing research tool: it
explores a 4M+ edge biomedical knowledge graph (PrimeKG) to surface and
explain candidate drugs for diseases with no approved treatment, with
every output framed as a research hypothesis for expert review, never a
clinical recommendation. The project's emphasis is on scientific
honesty under evaluation -- leakage-safe disease-held-out splits, a
single locked test set never touched during model development, and an
API/UI that report "not available" rather than fabricate a result when
no real ranking exists.

## Resume bullets

- Built an explainable drug-repurposing research pipeline over PrimeKG (8.1M edges): a leakage-safe,
  disease-held-out evaluation harness, path-quality and popularity baselines, TransE, and a sampled relational
  GNN (R-GCN) in PyTorch. Under a pre-registered protocol with one locked-test evaluation (100 held-out diseases,
  498 pairs), the R-GCN reached Hits@10 0.062 and MRR 0.033 against 0.016 and 0.010 for TransE.
- Designed a typed FastAPI + Pydantic service with an OpenAPI-to-TypeScript client pipeline, a precomputed-ranking
  serving contract, and a React research workspace over live PubMed, ClinicalTrials.gov, openFDA, DailyMed and
  Open Targets lookups; added CI and deployed it on Render and Vercel.
- Enforced the experiment protocol in code, not just in documentation: frozen model-selection rule, an
  exactly-once locked-test guard, checkpoint verification against the frozen spec, and provenance records;
  found and fixed integration bugs (a browser fetch error that made every request fail, and a
  ClinicalTrials.gov lookup that always failed) by testing the deployed system in a real browser.
- Ran 3 masked case studies (a known indication removed from the message-passing graph at inference; known drugs
  ranked 20, 151 and 190 of 7,957), reported as anecdotes, not validation.
- Pre-registered and ran a forward-looking "time-travel" test: for 50 held-out diseases, 7,376 drug-disease pairs
  were checked against PubMed and ClinicalTrials.gov for evidence appearing after the PrimeKG release date. Among
  pairs with no prior evidence, the R-GCN's later-evidence rate was 1.9% (38 of 2,003) vs 0.5% for random (higher,
  95% interval excludes zero) and 1.3% for a popularity baseline (no evidence of a difference). A co-mention is not
  evidence that a drug works. Reported with its failed-lookup rate (3.9%) and a sensitivity analysis. Extended to all
  100 held-out diseases (an exploratory follow-up chosen after that result): R-GCN 1.9% (78 of 4,042) vs 1.5% for
  popularity (still no evidence of a difference) and 0.5% for random (higher).

## What this project does not show

- No claim that any drug works: outputs are research hypotheses, and the absolute accuracy is low (the true drug is
  in the top 10 for about 6 in 100 held-out pairs).
- No significance interval for R-GCN vs TransE (TransE's per-disease results were not saved), and the path
  baseline ranks a smaller candidate set, so no ranking against it is claimed.
- Rankings are precomputed for 105 diseases, not live; 70 of the 105 bundles carry explanation paths, the rest scores only.
- The time-travel test does not show that the R-GCN beats a popularity baseline (no evidence of a difference on
  50 diseases, nor on all 100), its hits are literature co-mentions and registered trials rather than demonstrated efficacy, and
  3.9% of pairs could not be looked up on ClinicalTrials.gov.
- Not built: the TxGNN comparison, expert review, a triage shortlist.

## Tech stack

- **ML/graph**: Python, PyTorch, NetworkX, pandas -- PrimeKG adapter,
  path-finding, TransE/R-GCN embedding models, leakage-safe evaluation
  harness, case-study masking infrastructure.
- **API**: FastAPI, Pydantic, OpenAPI, deterministic schema export.
- **Frontend**: React, TypeScript, Vite, a generated typed API client
  (`openapi-typescript`).
- **External integrations**: PubMed E-utilities, ClinicalTrials.gov
  API, openFDA, DailyMed, Open Targets GraphQL API.
- **Deployment**: Render (backend, free tier) and Vercel (frontend), live; GitHub Actions CI (pytest and the
  frontend build).

## Research contribution

- A leakage-safe, disease-held-out train/validation/locked-test
  protocol with a documented candidate-universe caveat (path baseline's
  bounded candidate search vs. popularity/TransE/R-GCN's full
  7,957-drug universe), explicit about what "N times better" claims
  can and cannot mean across methods that rank different-sized
  candidate pools.
- A frozen, pre-registered R-GCN validation-search protocol (3 configs,
  fixed fanout/epochs/seed/candidate universe) run on Kaggle, with a
  documented, mechanical tie-break rule for selecting a winner --
  designed specifically to prevent post-hoc retuning after seeing
  results.
- A masked case-study harness (remove a known indication edge from the message-passing graph, confirm removal,
  re-encode, then re-rank), used for 3 case studies. Limitation stated everywhere it is cited: the weights were
  trained with that edge and not retrained, so this is weaker than a retrain-and-replay.
- A pre-registered time-travel protocol (cutoff, rankers, hit definition, statistics and result wording fixed before
  any lookup), with a dated amendment made before results were analysed, a second one extending it to all 100 diseases
  that states it was decided after a result was known (so that analysis is labelled exploratory), and a labelled
  sensitivity analysis for the pairs that could not be looked up. See [`docs/TIME_TRAVEL_RESULTS.md`](TIME_TRAVEL_RESULTS.md)
  and [`docs/TIME_TRAVEL_RESULTS_100.md`](TIME_TRAVEL_RESULTS_100.md).

## Engineering contribution

- A provenance layer that answers "is a usable model actually
  available" from read-only experiment JSON records alone, requiring
  both a record's own self-reported eligibility AND an explicitly
  configured checkpoint path -- never inferred automatically from a
  record's own claims, and covered by tests asserting it reads no
  locked-test label and loads no graph/checkpoint.
- An exception-backstop pattern across every external-API-calling route
  (PubMed/ClinicalTrials.gov/openFDA/DailyMed/Open Targets): each typed
  exception is handled first, then a generic backstop guarantees no
  unhandled 500 ever reaches a caller.
- A precomputed-ranking serving contract (`repurposemap.serving`)
  separating the offline exporter from the online reader as two
  genuinely distinct code paths, so that wiring in a real trained
  model's output is a data-export step, not a code change.

## Results

The one locked-test result for the frozen R-GCN, next to the path, popularity and TransE baselines, is in [`docs/FINAL_RESULTS.md`](FINAL_RESULTS.md). Headline: the frozen sampled R-GCN (`rgcn-wide`), evaluated once on the 100-disease / 498-pair locked test, beat the final TransE baseline on both MRR (0.0334 vs. 0.0100) and Hits@10 (0.0622 vs. 0.0161) under the pre-registered decision rule, though absolute performance on the full 7,957-drug universe remains weak. Caveats stated there: a small test set (100 diseases, 498 pairs), a path baseline that ranks a different candidate set, and no claim of clinical efficacy.

The pre-registered time-travel test is in [`docs/TIME_TRAVEL_RESULTS.md`](TIME_TRAVEL_RESULTS.md). Among top-50 pairs with no evidence at the PrimeKG release date (2022-04-25), later PubMed or trial evidence appeared for 1.9% of R-GCN pairs, 1.3% of popularity pairs and 0.5% of random pairs. The R-GCN rate is higher than random's (difference +1.4 points, 95% interval +0.5 to +2.4); against popularity there is no evidence of a difference (+0.6 points, interval -0.3 to +1.6). A hit is a co-mention or a registered trial, not evidence that a drug works.

The same test on all 100 locked-test diseases ([`docs/TIME_TRAVEL_RESULTS_100.md`](TIME_TRAVEL_RESULTS_100.md)) is exploratory, because that extension was chosen after the 50-disease result was known. Hit rates were 1.9% for R-GCN (78 of 4,042 new pairs), 1.5% for popularity and 0.5% for random. R-GCN is higher than random (difference +1.4 points, 95% interval +0.8 to +2.0); against popularity there is still no evidence of a difference (+0.4 points, interval -0.1 to +1.0), and the 50 added diseases on their own give the same picture.
