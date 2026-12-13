import { describe, expect, it } from "vitest";

import { categoryLabel, reactomeUrl, sharedPathways } from "./diseaseContext.js";

describe("sharedPathways", () => {
  const targets = [
    { approved_symbol: "A", pathways: [{ pathway_id: "R-1", pathway: "One" }, { pathway_id: "R-2", pathway: "Two" }] },
    { approved_symbol: "B", pathways: [{ pathway_id: "R-2", pathway: "Two" }, { pathway_id: "R-2", pathway: "Two" }] },
    { approved_symbol: "C", pathways: null },
  ];
  it("ranks by how many genes share a pathway and counts a gene once", () => {
    const result = sharedPathways(targets);
    expect(result.map((p) => p.pathwayId)).toEqual(["R-2", "R-1"]);
    expect(result[0]!.genes).toEqual(["A", "B"]);
  });
  it("respects the limit and handles no pathways", () => {
    expect(sharedPathways(targets, 1)).toHaveLength(1);
    expect(sharedPathways([{ approved_symbol: "X" }])).toEqual([]);
  });
  it("links to Reactome", () => {
    expect(reactomeUrl("R-HSA-1")).toBe("https://reactome.org/content/detail/R-HSA-1");
  });
});

describe("categoryLabel", () => {
  it("capitalises the first letter only", () => {
    expect(categoryLabel("nutritional or metabolic disease")).toBe("Nutritional or metabolic disease");
    expect(categoryLabel("")).toBe("");
  });
});
