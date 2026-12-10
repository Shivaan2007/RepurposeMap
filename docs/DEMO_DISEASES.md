# The first 5 diseases with a served ranking (historical; 105 are served now)

Written 2026-12-04 from the files in `data/serving/` and `case_studies/`. Only facts that can be checked in the repository
are stated. The earlier, informal reason for picking these diseases was **not recorded**, so no selection rationale is
claimed here.

| PrimeKG ID | Disease | Candidates served |
|---|---|---|
| 36691 | breast cancer | 10 |
| 35771 | breast neoplasm | 10 |
| 28347 | hereditary breast carcinoma | 10 |
| 84243 | squamous cell carcinoma of the corpus uteri | 10 |
| 84244 | undifferentiated carcinoma of the corpus uteri | 10 |

## What is true of all five

- Ranking method `rgcn`, full 7,957-drug candidate universe, generated 2026-11-27T03:38:15Z by the final R-GCN.
- None of the five is one of the 100 locked-test diseases (checked by ID against `ml/results/time_travel/rankings_100.json`).
  They were therefore not used to evaluate the model.
- Each bundle validates against the serving schema (`GET /ready` on the live API loads all five and reports 5).
- Each candidate carries a drug, a rank and a raw model score. **No candidate has explanation paths, safety flags or
  evidence attached.** The schema has a field for explanation paths and it is empty for every candidate. The app shows
  live PubMed, trial and label records separately and says the ranking was exported with scores only.

## Limits of this set

- It is narrow: three breast-related diseases and two uterine cancers, all cancers. It does not represent the range of
  diseases a visitor might search.
- The three masked case studies in `case_studies/` (`disease-28347`, `-35771`, `-36691`) are for the same three
  breast-related diseases. They are anecdotes about one disease family, not validation.
- Adding more diseases means running the exporter where the trained checkpoint lives: see `docs/EXPAND_RANKINGS.md`.
