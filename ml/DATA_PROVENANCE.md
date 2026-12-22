# PrimeKG provenance and TxGNN splits (PLAN.md gaps 1 and 2)

Both scripts need dataverse.harvard.edu, which the cloud sandbox cannot reach (403). Run them on your Mac. Neither has been run against the real services; the parsing/id helpers were tested on made-up data only.

## 1. PrimeKG build date and version

`python ml/scripts/fetch_primekg_provenance.py --csv data/raw/primekg/kg.csv`

Writes `ml/provenance/primekg_provenance.json`: every Dataverse version of the dataset, the first one containing `kg.csv` (datafile 6180620), a suggested time-travel cutoff, and whether your local file's MD5 matches Dataverse's.

Do **not** put the result into `PrimeKGFingerprint.release_version` / `snapshot_build_date`. They are hashed into `export_fingerprint`, so filling them changes it and breaks the match with the TransE locked-test result (`8e41f866…cb1aa`) and the checkpoint eligibility gate. Cite the provenance file next to results instead.

**Result (run 2026-10-26 on the owner's Mac, output in `ml/provenance/primekg_provenance.json`):** the local `kg.csv` has MD5 `aac8191d4fbc5bf09cdf8c3c78b4e75f`, which matches Dataverse's. The same MD5 appears in all three dataset versions (1.0 released 2022-04-25, 2.0 on 2022-04-28, 2.1 on 2022-05-02), so the file has not changed since the first release. **Time-travel cutoff: 2022-04-25T23:45:53Z.** The dataset record was created 2021-07-12, so the graph's content may be older than the cutoff; the cutoff is the release, not a rebuilt past (state this in one sentence in the write-up, as PLAN.md says). **The build date of the graph itself is still unknown** and is recorded as `null`; no release, create or download date is used in its place.

Background from the README (before the run) (from PrimeKG's README, 2026-10-26, maintainers' claims): first public on Dataverse in April 2022; the Dataverse files "remain unchanged" through the July 2023 rebuild; the README says nothing about whether the Dec 2023 OMIM extension was published there; PrimeKG is now superseded by OptimusKG. The exact release date is not known yet, so the cutoff is still open.

## 2. TxGNN splits

**Status: draft, never run; frozen for later.** The environment steps in the exporter's docstring are partly unverified (see there). Nothing here shows the output matches TxGNN's published splits.

`python ml/scripts/export_txgnn_splits.py --data-dir ~/txgnn_data --out-dir ml/experiments/txgnn_splits --export-dir ~/rgcn-export`

What the code review found:
- TxGNN does not ship split files. It generates them (`TxData.prepare_split`, seed 42; `complex_disease` plus nine disease areas) on **its own kg.csv** (Dataverse datafile 7144484), not the file this project uses (6180620). The two graphs may differ, so check the `txgnn_kg_csv_sha256` in the output and compare ids before comparing numbers.
- Its default test set is 5% of treatments by disease, a different set from this project's 100 locked-test diseases.
- A like-for-like number therefore means retraining on TxGNN's train pairs and scoring on its test pairs. Scoring the current models (trained on this project's split) on TxGNN's test diseases would leak. That retraining is the "run on TxGNN's splits" item in phase 4 and is not done.

## Dataset record

### PrimeKG (real dataset, local only)

- **Dataset:** PrimeKG, the Precision Medicine Knowledge Graph.
- **Source:** Harvard Dataverse, https://doi.org/10.7910/DVN/IXA7BM (persistent identifier `doi:10.7910/DVN/IXA7BM`).
- **File used:** `kg.csv`, the edge file. It holds 8,100,498 edges over 129,375 nodes.
- **Retrieved:** 5 October 2026.
- **SHA-256 (of `kg.csv`, 981,751,236 bytes):** `0a5a010fcd88dcec572a573d98c26c1c244a11567092b6161d3ded611cfb5c69`. Computed read-only (verified not to modify the file or its mtime); see `repurposemap.adapters.primekg.compute_file_fingerprint`. Recorded here, and in each benchmark result artifact, so a result can be tied to the exact bytes it was computed from.
- **Dataverse release:** `kg.csv` (datafile 6180620) is present, with the same MD5 (`aac8191d4fbc5bf09cdf8c3c78b4e75f`), in dataset versions 1.0 (released 2022-04-25), 2.0 (2022-04-28) and 2.1 (2022-05-02). The local file's MD5 matches Dataverse's, checked on 2026-10-26. Details and the raw API output: [ml/provenance/primekg_provenance.json](provenance/primekg_provenance.json), produced by `ml/scripts/fetch_primekg_provenance.py`.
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
