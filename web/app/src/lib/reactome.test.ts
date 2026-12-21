import { describe, expect, it } from "vitest";

import { diagramUrl, exactNameMatch, isAdmePathway, pathwayBrowserUrl, pickDrugPathway } from "./reactome.js";

const entries = [
  { stId: "R-ALL-9000001", name: "Meloxicam acetate", typeName: "Chemical Compound" },
  { stId: "R-ALL-9000002", name: "MELOXICAM", typeName: "Chemical Compound" },
];

describe("exactNameMatch", () => {
  it("takes the entry whose name is exactly the drug's, ignoring case", () => {
    expect(exactNameMatch(entries, "meloxicam")?.stId).toBe("R-ALL-9000002");
  });

  it("rejects a near miss rather than substituting it", () => {
    expect(exactNameMatch([entries[0]!], "meloxicam")).toBeNull();
    expect(exactNameMatch([{ stId: "x", name: "Gefitinib hydrochloride", typeName: "" }], "gefitinib")).toBeNull();
  });

  it("is null when Reactome returned nothing", () => {
    expect(exactNameMatch([], "meloxicam")).toBeNull();
  });
});

describe("pickDrugPathway", () => {
  it("skips pathways about how the body handles the drug", () => {
    const picked = pickDrugPathway([
      { stId: "R-HSA-1", name: "Aspirin ADME" },
      { stId: "R-HSA-2", name: "Metabolism of Angiotensinogen to Angiotensins" },
      { stId: "R-HSA-3", name: "Synthesis of Prostaglandins (PG) and Thromboxanes (TX)" },
    ]);
    expect(picked?.stId).toBe("R-HSA-3");
  });

  it("keeps Reactome's own order among the pathways it does use", () => {
    const picked = pickDrugPathway([
      { stId: "R-HSA-10", name: "TNF signaling" },
      { stId: "R-HSA-11", name: "Interleukin-10 signaling" },
    ]);
    expect(picked?.stId).toBe("R-HSA-10");
  });

  it("is null when every pathway is about handling the drug", () => {
    expect(pickDrugPathway([{ stId: "R-HSA-1", name: "Transport of small molecules" }])).toBeNull();
    expect(pickDrugPathway([])).toBeNull();
  });
});

describe("isAdmePathway", () => {
  it("recognises the handling pathways by name", () => {
    for (const name of ["Aspirin ADME", "Metabolism of vitamins", "Transport of bile salts", "Drug excretion"]) {
      expect(isAdmePathway(name)).toBe(true);
    }
  });

  it("leaves mechanism pathways alone", () => {
    for (const name of ["TNF signaling", "Signaling by EGFR in Cancer", "Nucleotide interconversion"]) {
      expect(isAdmePathway(name)).toBe(false);
    }
  });
});

describe("Reactome URLs", () => {
  it("asks for the diagram with the drug highlighted", () => {
    const url = diagramUrl("R-HSA-2162123", { select: "R-ALL-9000002" });
    expect(url.startsWith("https://reactome.org/ContentService/exporter/diagram/R-HSA-2162123.png?")).toBe(true);
    expect(url).toContain("sel=R-ALL-9000002");
  });

  it("flags genes when the figure came from the target route", () => {
    expect(diagramUrl("R-HSA-1", { flag: ["RRM1", "EEF2"] })).toContain("flg=RRM1%2CEEF2");
  });

  it("links the pathway in Reactome's own browser", () => {
    expect(pathwayBrowserUrl("R-HSA-1")).toBe("https://reactome.org/PathwayBrowser/#/R-HSA-1");
  });
});
