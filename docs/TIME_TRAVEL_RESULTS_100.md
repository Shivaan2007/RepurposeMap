# Time-travel test: extension to all 100 locked-test diseases

Protocol: `ml/TIME_TRAVEL_PROTOCOL.md`, Amendment 2 (2026-11-30). The extension was chosen **after** the 50-disease result was known. Cutoff 2022-04-25; later evidence counted through 2026-11-28 for every disease. Top 50 drugs per ranker. A hit is a co-mention in a PubMed title/abstract or a registered trial, not evidence that a drug works.

## Original 50 diseases (the pre-registered result)

| Ranker | Pairs | Had prior evidence | New pairs | Hits | Hit rate | Papers only | Trials only | Macro avg | Errors |
|---|---|---|---|---|---|---|---|---|---|
| R-GCN | 2500 | 437 | 2003 | 38 | 1.9% | 1.6% | 0.3% | 3.1% | 60 |
| Popularity | 2500 | 351 | 2099 | 27 | 1.3% | 1.1% | 0.3% | 1.7% | 50 |
| Random | 2500 | 70 | 2249 | 12 | 0.5% | 0.3% | 0.2% | 0.6% | 181 |

- No evidence of a difference between R-GCN and popularity (difference +0.006, 95% interval -0.003 to +0.016; interval includes zero). Resamples used 10000, dropped 0.
- R-GCN's new-pair hit rate is higher than random's (difference +0.014, 95% interval +0.005 to +0.024). Resamples used 10000, dropped 0.

Sensitivity (failed trial lookups counted as no trials, not the pre-registered rule):
- No evidence of a difference between R-GCN and popularity (difference +0.006, 95% interval -0.003 to +0.015; interval includes zero).
- R-GCN's new-pair hit rate is higher than random's (difference +0.013, 95% interval +0.005 to +0.023).

## The 50 added diseases on their own (not seen when the extension was decided)

| Ranker | Pairs | Had prior evidence | New pairs | Hits | Hit rate | Papers only | Trials only | Macro avg | Errors |
|---|---|---|---|---|---|---|---|---|---|
| R-GCN | 2500 | 454 | 2039 | 40 | 2.0% | 1.6% | 0.4% | 2.5% | 7 |
| Popularity | 2500 | 431 | 2069 | 35 | 1.7% | 1.4% | 0.2% | 3.4% | 0 |
| Random | 2500 | 83 | 2291 | 12 | 0.5% | 0.4% | 0.1% | 0.6% | 126 |

- No evidence of a difference between R-GCN and popularity (difference +0.003, 95% interval -0.005 to +0.010; interval includes zero). Resamples used 10000, dropped 0.
- R-GCN's new-pair hit rate is higher than random's (difference +0.014, 95% interval +0.007 to +0.023). Resamples used 10000, dropped 0.

Sensitivity (failed trial lookups counted as no trials, not the pre-registered rule):
- No evidence of a difference between R-GCN and popularity (difference +0.003, 95% interval -0.005 to +0.010; interval includes zero).
- R-GCN's new-pair hit rate is higher than random's (difference +0.015, 95% interval +0.007 to +0.023).

## All 100 diseases (exploratory: the extension was chosen after a result was known)

| Ranker | Pairs | Had prior evidence | New pairs | Hits | Hit rate | Papers only | Trials only | Macro avg | Errors |
|---|---|---|---|---|---|---|---|---|---|
| R-GCN | 5000 | 891 | 4042 | 78 | 1.9% | 1.6% | 0.4% | 2.8% | 67 |
| Popularity | 5000 | 782 | 4168 | 62 | 1.5% | 1.3% | 0.3% | 2.6% | 50 |
| Random | 5000 | 153 | 4540 | 24 | 0.5% | 0.4% | 0.2% | 0.6% | 307 |

- No evidence of a difference between R-GCN and popularity (difference +0.004, 95% interval -0.001 to +0.010; interval includes zero). Resamples used 10000, dropped 0.
- R-GCN's new-pair hit rate is higher than random's (difference +0.014, 95% interval +0.008 to +0.020). Resamples used 10000, dropped 0.

Sensitivity (failed trial lookups counted as no trials, not the pre-registered rule):
- No evidence of a difference between R-GCN and popularity (difference +0.004, 95% interval -0.001 to +0.010; interval includes zero).
- R-GCN's new-pair hit rate is higher than random's (difference +0.014, 95% interval +0.008 to +0.020).

## Reading this result

- Lookup errors over all 100 diseases: 424 of 15000 ranker-pairs (R-GCN 67, popularity 50, random 307), mostly HTTP 400 from ClinicalTrials.gov on long chemical names. They are excluded, as pre-registered.
- Wording rules from the protocol apply to each analysis separately. A difference seen only in the 100-disease analysis is exploratory.
- Name matching uses PrimeKG's own names with no synonyms, and popular drugs gain papers faster over time, so popularity is a strong baseline.
- Timing: the original 50 diseases were queried on 2026-11-28 and the 50 added ones on 2026-11-30. The PubMed window end is 2026-11-28 for all of them, but ClinicalTrials.gov returns whatever is registered when it is queried, so a trial registered in those two days could count for an added disease and not for an original one. The effect is expected to be very small.
- The original 50-disease numbers were reproduced exactly from the same cached lookups, so adding the new diseases did not change them.
