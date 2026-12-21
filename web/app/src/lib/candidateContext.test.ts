import { describe, expect, it } from "vitest";

import { associatedTargets, candidateContextKey, contextFor, openTargetsDrugUrl, stageLabel, stageSummary, stageTone } from "./candidateContext.js";

describe("stageLabel", () => {
  it("relabels known Open Targets stage codes", () => {
    expect(stageLabel("APPROVAL")).toBe("Approved");
    expect(stageLabel("PHASE_2_3")).toBe("Phase 2/3");
    expect(stageLabel("UNKNOWN")).toBe("Phase not stated");
  });
  it("shows an unrecognised code tidied, not guessed", () => {
    expect(stageLabel("SOME_NEW_STAGE")).toBe("Some new stage");
  });
});

describe("stageTone", () => {
  it("flags approval, cautions trials, leaves the rest neutral", () => {
    expect(stageTone("APPROVAL")).toBe("accent");
    expect(stageTone("PHASE_1")).toBe("caution");
    expect(stageTone("EARLY_PHASE_1")).toBe("caution");
    expect(stageTone("PRECLINICAL")).toBe("neutral");
  });
});

describe("stageSummary", () => {
  it("separates no match, no record and a recorded stage", () => {
    expect(stageSummary({ drug_name: "A", chembl_id: null })).toBe("Not matched to an Open Targets drug");
    expect(stageSummary({ drug_name: "A", chembl_id: "CHEMBL1", clinical_stage: null })).toBe("No clinical record for this disease");
    expect(stageSummary({ drug_name: "A", chembl_id: "CHEMBL1", clinical_stage: "PHASE_3" })).toBe("Phase 3 for this disease");
  });
});

describe("associatedTargets", () => {
  it("puts associated targets first by score and keeps a null score out of them", () => {
    const { associated, other } = associatedTargets([
      { approved_symbol: "X", disease_association_score: null },
      { approved_symbol: "Y", disease_association_score: 0.2 },
      { approved_symbol: "Z", disease_association_score: 0.7 },
    ]);
    expect(associated.map((t) => t.approved_symbol)).toEqual(["Z", "Y"]);
    expect(other.map((t) => t.approved_symbol)).toEqual(["X"]);
  });
  it("treats a score of zero as associated, not missing", () => {
    expect(associatedTargets([{ approved_symbol: "Q", disease_association_score: 0 }]).associated).toHaveLength(1);
  });
});

describe("lookups", () => {
  it("keys by disease and drugs case-insensitively", () => {
    expect(candidateContextKey(" Asthma ", ["Drug A", "drug b"])).toBe(candidateContextKey("asthma", ["drug a", "DRUG B"]));
    expect(candidateContextKey("asthma", ["a", "b"])).not.toBe(candidateContextKey("asthma", ["b", "a"]));
  });
  it("finds a drug's context case aside", () => {
    expect(contextFor([{ drug_name: "Montelukast" }], "montelukast ")?.drug_name).toBe("Montelukast");
    expect(contextFor([], "x")).toBeNull();
  });
  it("links to the Open Targets drug page", () => {
    expect(openTargetsDrugUrl("CHEMBL787")).toBe("https://platform.opentargets.org/drug/CHEMBL787");
  });
});
