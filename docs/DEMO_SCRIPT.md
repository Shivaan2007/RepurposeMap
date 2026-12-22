# Guided demo

A five-minute walkthrough of the [live site](https://repurposemap.vercel.app). To run it on your own machine instead, follow [DEMO.md](../DEMO.md).

Open the site a minute early. The API sleeps when idle, so its first response can take 30 to 60 seconds.

| Step | Do | Point out |
|:---:|---|---|
| **1** | On the home page, choose **Browse all 105 diseases with a ranking** and pick **breast cancer** | The site says up front which diseases it can rank |
| **2** | Open **Candidates** | Ten drugs from a universe of 7,957, with raw model scores. A score is not a probability |
| **3** | Select **Gefitinib** | Its clinical stage for this disease and its targets, from Open Targets |
| **4** | Open **Biology** and scroll to **Explanation paths** | Gefitinib targets EGFR, which PrimeKG associates with breast cancer. The path describes the graph, not the model's reasoning |
| **5** | Continue to **Pathway figure** | Reactome's own diagram, not one drawn for this project |
| **6** | Open **Targets** | Tractability, tissue expression and prioritisation factors |
| **7** | Open **Evidence** and look up the pair | Four live sources, each reporting whether it answered. A paper or a trial is not proof that a drug works |
| **8** | Add a second drug and open **Compare** | Facts side by side, with no winner chosen |
| **9** | Save a note, then open **Research brief** | The brief downloads as Markdown, with limitations and provenance |
| **10** | Search **psoriasis** | No ranking exists, and the site says so instead of guessing |
| **11** | Open **How well does it work?** and **Provenance** | The test result in plain language, and the artifact behind each ranking |

## What to say about the results

- On 100 held-out diseases, evaluated once, R-GCN reached Hits@10 0.062 and MRR 0.033, against 0.016 and 0.010 for TransE.
- That is weak in absolute terms: about 6 in 100 known treatments reach the top 10.
- A separate forward-looking test found no evidence of a difference between R-GCN and a popularity baseline.

Check these against [FINAL_RESULTS.md](FINAL_RESULTS.md) and [TIME_TRAVEL_RESULTS.md](TIME_TRAVEL_RESULTS.md) before presenting.

## What not to say

- That any drug works, or is recommended, for a disease.
- That rankings are computed live. They are precomputed; the evidence and biology lookups are live.
- That R-GCN beats the path baseline. The two rank different candidate sets.
