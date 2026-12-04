import { describe, expect, it } from "vitest";
import type { components } from "@repurposemap/api-client";

import { buildResearchBrief } from "./researchBrief.js";

type RankingResponse = components["schemas"]["RankingResponse"];

const base = { disease: "breast cancer", pins: [], notes: [], dataSource: null, generatedAt: "2026-12-04T00:00:00Z" };

function ranking(): RankingResponse {
  return {
    model_status: "available",
    ranking_method: "rgcn",
    serving_mode: "precomputed",
    candidate_universe: "full universe",
    generated_at: "2026-11-27",
    candidates: [{ drug_id: "1", drug_name: "Hydroxyurea", scores: [{ method: "rgcn", value: 7.1812 }] }],
  } as unknown as RankingResponse;
}

describe("buildResearchBrief", () => {
  it("says plainly when there is no ranking, and invents none", () => {
    const text = buildResearchBrief({ ...base, ranking: null });
    expect(text).toContain("No drug ranking is available");
    expect(text).not.toContain("| Rank |");
  });
  it("lists ranked drugs with raw scores and the not-a-recommendation framing", () => {
    const text = buildResearchBrief({ ...base, ranking: ranking() });
    expect(text).toContain("| 1 | Hydroxyurea | 7.181 |");
    expect(text).toContain("not medical advice");
    expect(text).toContain("No explanation paths were exported");
  });
  it("marks evidence that was never looked up instead of implying zero", () => {
    const text = buildResearchBrief({ ...base, ranking: null, pins: [{ drugName: "X", rank: null, score: null, evidence: undefined }] });
    expect(text).toContain("Evidence not looked up in this session.");
  });
});
