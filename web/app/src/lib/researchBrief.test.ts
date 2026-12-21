import { describe, expect, it } from "vitest";

import { briefToMarkdown, buildBriefDoc, universeSuffix } from "./researchBrief.js";
import type { BriefInput } from "./researchBrief.js";
import type { CandidateDrug, RankingResponse } from "./types.js";

const candidate: CandidateDrug = {
  drug_id: "DB1",
  drug_name: "drugA",
  scores: [{ method: "precomputed", value: 0.9, rank: 1 }],
  evidence: [],
  safety_flags: [],
  explanation_paths: [
    {
      path_score: 0.4,
      steps: [
        { source_id: "DB1", source_name: "drugA", source_type: "drug", relation: "drug_protein", display_relation: "targets", target_id: "G1", target_name: "GENE1", target_type: "gene/protein" },
        { source_id: "G1", source_name: "GENE1", source_type: "gene/protein", relation: "disease_protein", display_relation: null, target_id: "D1", target_name: "disease X", target_type: "disease" },
      ],
    },
  ],
};

const ranking = {
  disease_query: { disease_name: "disease X", top_k: 10 },
  candidates: [candidate],
  model_status: "ready",
  serving_mode: "precomputed",
  ranking_method: "rgcn",
  candidate_universe: "all drugs",
  generated_at: "2026-11-05T00:00:00+00:00",
  artifact: { source_experiment_file: "exp.json", source_commit: null, candidate_universe_size: 7957 },
  disclaimer: "d",
} as unknown as RankingResponse;

const base: BriefInput = { disease: "disease X", ranking, selected: { candidate, rank: 1 }, pins: [], notes: [], dataSource: "PrimeKG", dataRetrieved: null, generatedAt: "2026-12-10T00:00:00Z" };

describe("research brief", () => {
  it("includes the real paths and the recorded provenance, and says what is not recorded", () => {
    const markdown = briefToMarkdown(buildBriefDoc(base));
    expect(markdown).toContain("drugA --targets--> GENE1 --disease protein--> disease X");
    expect(markdown).toContain("7,957 drugs");
    expect(markdown).toContain("exp.json");
    expect(markdown).toContain("source commit not recorded");
    expect(markdown).not.toContain("No explanation paths were exported");
  });
  it("adds Open Targets context with its source when it was loaded, and only then", () => {
    const withContext = briefToMarkdown(
      buildBriefDoc({
        ...base,
        openTargets: {
          diseaseId: "MONDO_X",
          diseaseName: "disease X",
          retrievedAt: "2026-12-10T00:00:00Z",
          candidates: [{ drug_name: "drugA", chembl_id: "CHEMBL1", clinical_stage: "PHASE_2", targets: [{ approved_symbol: "GENE1", disease_association_score: 0.5 }, { approved_symbol: "GENE2", disease_association_score: null }] }],
        },
      }),
    );
    expect(withContext).toContain("Open Targets context");
    expect(withContext).toContain("Phase 2 for this disease; targets GENE1 0.50");
    expect(withContext).not.toContain("GENE2");
    expect(withContext).toContain("disease X (MONDO_X)");
    expect(briefToMarkdown(buildBriefDoc(base))).not.toContain("Open Targets context");
  });

  it("never invents a ranking when none is available", () => {
    const markdown = briefToMarkdown(buildBriefDoc({ ...base, ranking: null, selected: null }));
    expect(markdown).toContain("No drug ranking is available");
    expect(markdown).toContain("Ranking artifact: none for this disease");
  });
  it("reports unlooked-up evidence honestly", () => {
    const markdown = briefToMarkdown(buildBriefDoc({ ...base, pins: [{ drugName: "drugA", rank: 1, score: 0.9, evidence: undefined }] }));
    expect(markdown).toContain("Evidence not looked up in this session.");
  });
});

describe("universeSuffix", () => {
  it("does not repeat a size the description already states", () => {
    expect(universeSuffix({ candidate_universe: "full universe (7957 drugs)", artifact: { candidate_universe_size: 7957 } })).toBe("");
  });
  it("adds the size when the description lacks it", () => {
    expect(universeSuffix({ candidate_universe: "full universe", artifact: { candidate_universe_size: 7957 } })).toBe(" (7,957 drugs)");
  });
  it("adds nothing when the size is not recorded", () => {
    expect(universeSuffix({ candidate_universe: "x", artifact: null })).toBe("");
  });
});
