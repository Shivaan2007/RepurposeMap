import { describe, expect, it } from "vitest";

import { byDrugInTitle, excerpt, freshness, headline, phaseLabel, safetyView, yearOf } from "./evidenceModel.js";
import { chainFromPath, intermediates } from "./pathModel.js";

describe("safetyView", () => {
  it("reads the label section the openFDA description starts with", () => {
    const view = safetyView({ source: "openfda", boxed_warning_present: true, description: "boxed_warning: WARNING: HEMATOLOGIC REACTIONS. Quinine use for nocturnal leg cramps may cause serious reactions." });
    expect(view.category).toBe("Boxed warning");
    expect(view.kind).toBe("regulatory");
    expect(view.headline.toLowerCase()).toContain("hematologic reactions");
  });
  it("does not call a DailyMed listing a warning", () => {
    const view = safetyView({ source: "dailymed", boxed_warning_present: false, description: "QUININE SULFATE capsule (published Jan 5, 2023)" });
    expect(view.kind).toBe("listing");
    expect(view.publishedDate).toBe("Jan 5, 2023");
    expect(view.headline).toBe("QUININE SULFATE capsule");
  });
  it("reports a label with no warning text as empty", () => {
    expect(safetyView({ source: "openfda", boxed_warning_present: false, description: "No boxed warning, contraindication, warnings or adverse-reactions text in this label." }).kind).toBe("empty");
  });
});

describe("text helpers", () => {
  it("clips at a word boundary and leaves short text alone", () => {
    expect(excerpt("one two three four five six", 14)).toBe("one two three...");
    expect(excerpt("short", 14)).toBe("short");
  });
  it("takes the first sentence as a headline", () => {
    expect(headline("First sentence here. Second one follows.")).toBe("First sentence here");
  });
  it("puts papers whose title names the drug first", () => {
    const rows = [{ title: "Other" }, { title: "Sildenafil in PAH" }];
    expect(byDrugInTitle(rows, "sildenafil")[0]?.title).toBe("Sildenafil in PAH");
  });
  it("reads years and phases", () => {
    expect(yearOf("2021-05-02")).toBe("2021");
    expect(yearOf(null)).toBeNull();
    expect(phaseLabel("PHASE2_PHASE3")).toBe("Phase 2 / Phase 3");
  });
});

describe("freshness", () => {
  const now = new Date("2026-12-10T12:00:00Z");
  it("says hours for recent retrievals and a date for old ones", () => {
    expect(freshness("2026-12-10T09:00:00Z", now)).toBe("Updated 3 hours ago");
    expect(freshness("2026-12-01T09:00:00Z", now)).toBe("Retrieved Dec 1, 2026");
    expect(freshness(null, now)).toBeNull();
  });
});

describe("pathModel", () => {
  const path = {
    path_score: 0.5,
    steps: [
      { source_id: "d1", source_name: "drugA", source_type: "drug", relation: "drug_protein", display_relation: "targets", target_id: "p1", target_name: "GENE1", target_type: "gene/protein" },
      { source_id: "p1", source_name: "GENE1", source_type: "gene/protein", relation: "disease_protein", display_relation: null, target_id: "x", target_name: "disease X", target_type: "disease" },
    ],
  };
  it("builds alternating nodes and relations in recorded order", () => {
    const chain = chainFromPath(path);
    expect(chain.nodes.map((n) => n.name)).toEqual(["drugA", "GENE1", "disease X"]);
    expect(chain.edges.map((e) => e.relation)).toEqual(["targets", "disease protein"]);
    expect(intermediates([path]).map((n) => n.name)).toEqual(["GENE1"]);
  });
});
