# Widening the ranked-disease list from 5 to 105

The app only shows a drug ranking for diseases that have a file in `data/serving/`. This was written when only 5 diseases had a file; the list has since been widened to 105 (the 100 locked-test diseases plus the earlier 5). The ranking numbers have to come from the trained model, so
this step has to run on the machine that has the final R-GCN checkpoint and its export directory (where `rgcn-final` was
trained and evaluated). It does not run on the web host.

## Run it

From the repository root, on that machine, with the same paths you used for the first 5 diseases (historical):

```bash
python ml/scripts/export_model_rankings.py \
    --export-dir ml/data/transe_export \
    --checkpoint final_rgcn_checkpoint.pt \
    --model rgcn \
    --disease-id 27446 --disease-id 28005 --disease-id 28059 --disease-id 28208 --disease-id 28313 --disease-id 28542 \
    --disease-id 28640 --disease-id 28921 --disease-id 29275 --disease-id 29408 --disease-id 29606 --disease-id 29887 \
    --disease-id 29908 --disease-id 30371 --disease-id 30494 --disease-id 30602 --disease-id 30715 --disease-id 30816 \
    --disease-id 30827 --disease-id 31245 --disease-id 31768 --disease-id 32293 --disease-id 32354 --disease-id 32617 \
    --disease-id 32635 --disease-id 32702 --disease-id 32710 --disease-id 32847 --disease-id 33249 --disease-id 33334 \
    --disease-id 33494 --disease-id 33518 --disease-id 33534 --disease-id 33567 --disease-id 33586 --disease-id 33589 \
    --disease-id 33591 --disease-id 33602 --disease-id 33625 --disease-id 33643 --disease-id 33657 --disease-id 35523 \
    --disease-id 35745 --disease-id 35786 --disease-id 35823 --disease-id 35849 --disease-id 35909 --disease-id 35956 \
    --disease-id 36068 --disease-id 36112 --disease-id 36344 --disease-id 36348 --disease-id 36527 --disease-id 36751 \
    --disease-id 36821 --disease-id 36909 --disease-id 37166 --disease-id 37343 --disease-id 37438 --disease-id 37558 \
    --disease-id 37613 --disease-id 37738 --disease-id 37753 --disease-id 37759 --disease-id 37887 --disease-id 38018 \
    --disease-id 38550 --disease-id 38640 --disease-id 38641 --disease-id 39535 --disease-id 39619 --disease-id 39773 \
    --disease-id 39774 --disease-id 39815 --disease-id 83826 --disease-id 83839 --disease-id 83921 --disease-id 83929 \
    --disease-id 83960 --disease-id 83978 --disease-id 83988 --disease-id 83997 --disease-id 84013 --disease-id 84046 \
    --disease-id 84080 --disease-id 84085 --disease-id 84111 --disease-id 84115 --disease-id 84133 --disease-id 84155 \
    --disease-id 84183 --disease-id 84203 --disease-id 84204 --disease-id 84226 --disease-id 84229 --disease-id 84239 \
    --disease-id 84260 --disease-id 84263 --disease-id 84297 --disease-id 84319 \
    --top-k 10 \
    --ranking-method rgcn \
    --source-experiment-file ml/experiments/rgcn_final_locked_test_<commit>.json \
    --output-dir data/serving/
```

Replace `<commit>` with the same value you used before. Then check that `data/serving/` holds 105 `.json` files, commit and
push them, and the Render API will serve them after its next deploy. The app reads the list from the API, so no front-end change is needed.

## Notes

- The script scores every drug in the full 7,957-drug universe and keeps the top 10. It never edits a score.
- These 100 are diseases the model never saw during training, so their rankings are the held-out kind described in
  `docs/FINAL_RESULTS.md`. State that wherever you describe them.
- A ranking is a research hypothesis. Nobody has reviewed these lists clinically.

## Adding explanation paths (optional flag)

Add `--with-explanation-paths` to the same command, plus `--primekg-csv data/raw/primekg/kg.csv` if the graph is not at the
default path. For each ranked drug it attaches up to 3 short graph paths (at most 3 hops) from the drug to the disease, using
the same relation policy and path scoring as the path baseline. It prints how many candidates got at least one path.

What it does and does not do:

- It never changes a rank or a score. A test checks this.
- Every direct drug-disease edge is hidden, so a known indication is never shown as its own explanation.
- Paths with any "caution" hop (a drug's side effect matching a disease symptom, exposures, ontology parent links) are dropped; add `--include-caution-paths` to keep them.
- A drug with no path within 3 hops gets none, shown honestly as no path.
- A path is connectivity in a knowledge graph. It is not evidence that the drug works.
- Tested here on a small synthetic graph. The end-to-end script test needs torch and was skipped in this environment, so run the
  command on a few diseases first and open one output file before running all 105.

## Check the output before committing

```bash
PYTHONPATH=ml/src python3 ml/scripts/check_serving_bundles.py data/serving --expected-count 105 --baseline-dir <folder holding the previous 5 bundles>
```

It never edits files. It confirms every file validates, each has 10 candidates, every path runs from the drug to the disease, no
path uses an indication/contraindication/off-label relation or a caution hop, and (with `--baseline-dir`) that the diseases
that were already served kept identical drugs and scores. It prints `OK` or lists each problem and exits non-zero.
