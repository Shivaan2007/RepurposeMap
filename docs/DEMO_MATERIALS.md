# Demo/portfolio materials (current V1 state)

Supporting material for showing RepurposeMap to someone else -- a
screenshot checklist, two narration scripts at different lengths, and a
GitHub project description. Companion to `docs/DEMO_SCRIPT.md` (the full
click-through demo walkthrough) and `docs/PORTFOLIO.md` (resume bullets,
tech stack, research/engineering contributions).

State as of 2026-12-10: the frozen R-GCN has been evaluated once on the locked test (see
[`docs/FINAL_RESULTS.md`](FINAL_RESULTS.md)), 105 precomputed R-GCN rankings are served, and the app is live at
https://repurposemap.vercel.app (API: https://repurposemap-api.onrender.com). Same ground rule as before: state only what
is true, and **never** describe the rankings as live model inference, as evidence that a drug works, or as a
validated benchmark. Update this file, `docs/DEMO_SCRIPT.md` and `docs/PORTFOLIO.md` together if anything changes.

## Screenshots

Files 02 to 06 and 11 to 13 were retaken on 2026-12-21 and the rest earlier in December 2026, from the running app in a real browser (1440 px wide at 2x, light mode), with real data in every
field. Nothing is mocked or edited.

| File | What it shows |
|---|---|
| [`01-home.png`](screenshots/01-home.png) | Home page: plain-language intro, search box, example diseases with a ranking, the research-only notice. |
| [`02-overview.png`](screenshots/02-overview.png) | Overview for breast cancer: ranking status and artifact, top candidates, top genes, evidence-source status. |
| [`03-ranked-candidates.png`](screenshots/03-ranked-candidates.png) | Full candidate list, with raw scores, explanation-path counts and the context pane for the selected candidate. |
| [`04-evidence-lookup.png`](screenshots/04-evidence-lookup.png) | Evidence lookup (PubMed, ClinicalTrials.gov, openFDA, DailyMed) with per-source status. |
| [`05-compare.png`](screenshots/05-compare.png) | Compare matrix (Ranking / Biology / Live evidence / Research context), bars from zero, "Not looked up" and "Unavailable" shown explicitly. |
| [`06-research-brief.png`](screenshots/06-research-brief.png) | Research brief preview with copy and Markdown download. |
| [`07-not-ranked-overview.png`](screenshots/07-not-ranked-overview.png) | A disease with no ranking (psoriasis): honest explanation, biology still shown. |
| [`08-disease-biology.png`](screenshots/08-disease-biology.png) | Disease biology: an About panel (Open Targets description, categories, reported phenotypes, Reactome pathway links), explanation-path chains, and Open Targets genes. |
| [`09-target-scorecard.png`](screenshots/09-target-scorecard.png) | Target scorecard from Open Targets, linked to the selected candidate's paths. |
| [`10-how-well-does-it-work.png`](screenshots/10-how-well-does-it-work.png) | About page: results and limits in plain language. |
| [`11-provenance.png`](screenshots/11-provenance.png) | Provenance page: source experiment, candidate universe, serving mode, and fields "Not recorded" in the artifact. |
| [`12-explanation-paths.png`](screenshots/12-explanation-paths.png) | Explanation paths for Gefitinib and breast cancer: 2- and 3-hop routes with their heuristic quality. |
| [`13-reactome-pathway.png`](screenshots/13-reactome-pathway.png) | Reactome's own pathway figure for the selected candidate, with licence and source. |

Not captured: the Markdown file the brief button downloads (its structure is covered by unit tests).

## 60-90 second demo script (elevator pitch)

For a context where you have one breath to make the point -- a portfolio
video intro, a hallway conversation, the first 90 seconds of a longer demo.

> RepurposeMap is a research tool for finding existing drugs that might
> treat a disease with no approved treatment -- drug repurposing. It
> searches a 4-million-edge biomedical knowledge graph, and for any
> candidate it finds, it pulls in live evidence: has anyone studied this
> combination, is there a clinical trial, is there a safety warning. The
> part I actually care about most is that it never pretends to know
> something it doesn't -- [open the system block in the left rail] this tells you honestly
> whether a real ranking model is available right now, instead of showing
> a plausible-looking fake number. That's a deliberate design choice, not
> a missing feature: a wrong confident number in a drug-discovery tool is
> worse than an honest "not yet." [open a ranked disease, e.g. breast neoplasm]
> This is a real ranking from a relational graph neural network I trained and
> evaluated exactly once on a locked set of 100 held-out diseases -- it beats my
> TransE baseline (Hits@10 0.062 vs 0.016), but it is still weak in absolute terms
> and it is precomputed for 105 diseases, not live. [one real query -- disease
> biology or evidence lookup] That part is live, real data, right now.

(Everything in the brackets is a stage direction; the numbers are from
`docs/FINAL_RESULTS.md`. Do not add a claim that it finds new treatments.)

Re-check the numbers against `docs/FINAL_RESULTS.md` before using this.

## 2-minute technical walkthrough

For an audience that will ask "how does the ranking actually work" --
engineers, technical interviewers. Assumes `docs/DEMO_SCRIPT.md`'s full
click-through as the backing material; this is the narration to go with
steps 1-3 and 9 of it, compressed.

> The core idea: PrimeKG gives you a huge, typed biomedical graph -- drugs,
> diseases, genes, pathways, millions of edges, each edge typed by relation.
> I built three ways to rank candidate drugs for a disease on top of it.
> The simplest is a path-quality heuristic: find paths between drug and
> disease through the graph, score them by relation type and penalize hub
> nodes and promiscuous drugs that connect to everything. That's explainable
> by construction -- you get the actual path as the explanation -- but it
> only ranks the bounded candidate set it can reach by search, not the full
> drug universe. Second is popularity, a dumb baseline: rank by raw graph
> degree, full 7,957-drug universe, no learning at all -- it exists so any
> learned model has something real to beat. Third is TransE, a translational
> knowledge-graph embedding model -- I ran a validation search, trained the
> winner, and evaluated it exactly once against a locked, held-out test set
> of 100 diseases that no model selection ever touched. It didn't beat the
> path baseline on the locked test, which is itself a real result: a pure
> embedding model isn't picking up enough of PrimeKG's relational structure
> on its own. That's what motivated the next model, R-GCN -- a relational
> graph neural network that conditions directly on edge types instead of
> compressing everything into one embedding geometry. I picked its configuration
> on validation only, trained it once, and evaluated it once on the same locked
> test: Hits@10 0.062 and MRR 0.033, against 0.016 and 0.010 for TransE. By the
> rule I fixed in advance -- both metrics have to be higher -- that counts as an
> improvement over TransE. It is not better than the path baseline on Hits@10,
> and those two rank different-sized candidate sets, so I don't claim a ranking
> between them; and with 498 pairs I can't give a significance interval, because
> I never saved TransE's per-disease results. The model's output is exported
> through a serving layer so the API and UI read precomputed files, not a live
> model -- 105 diseases today.

## GitHub project description

Short (for the repo's "About" field, ~350 characters):

> Explainable drug-repurposing research tool over a 4M-edge biomedical
> knowledge graph (PrimeKG). Path-quality, popularity, TransE and R-GCN rankers
> evaluated on a leakage-safe, disease-held-out, single-locked-test protocol.
> FastAPI + React, live PubMed/ClinicalTrials.gov/openFDA/DailyMed/Open Targets
> evidence. Research hypotheses only, not treatment recommendations.

One-line topics/tags: `drug-repurposing`, `knowledge-graph`,
`graph-neural-networks`, `fastapi`, `react`, `bioinformatics`,
`explainable-ai`.
