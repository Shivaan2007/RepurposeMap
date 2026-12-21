import { describe, expect, it } from "vitest";

import { diagramUrl, exactNameMatch, isAdmePathway, pathwayBrowserUrl, pickDrugPathway, plainName } from "./reactome.js";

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

describe("plainName", () => {
  it("strips the markup Reactome's search wraps around a match", () => {
    expect(plainName('<span class="highlighting" >meloxicam</span>')).toBe("meloxicam");
  });
});

describe("pickDrugPathway", () => {
  it("skips pathways about how the body handles the drug", () => {
    const picked = pickDrugPathway([
      { stId: "R-HSA-1", name: "Aspirin ADME", hasDiagram: true },
      { stId: "R-HSA-2", name: "Phase I - Functionalization of compounds", hasDiagram: true },
      { stId: "R-HSA-3", name: "Synthesis of Prostaglandins (PG) and Thromboxanes (TX)", hasDiagram: true },
    ]);
    expect(picked?.stId).toBe("R-HSA-3");
  });

  it("skips a pathway Reactome has no diagram for, since it would export empty", () => {
    const picked = pickDrugPathway([
      { stId: "R-HSA-1236382", name: "Constitutive Signaling by Ligand-Responsive EGFR Cancer Variants", hasDiagram: false },
      { stId: "R-HSA-9664565", name: "Signaling by ERBB2 KD Mutants", hasDiagram: true },
    ]);
    expect(picked?.stId).toBe("R-HSA-9664565");
  });

  it("keeps Reactome's own order among the pathways it does use", () => {
    const picked = pickDrugPathway([
      { stId: "R-HSA-10", name: "TNF signaling", hasDiagram: true },
      { stId: "R-HSA-11", name: "Interleukin-10 signaling", hasDiagram: true },
    ]);
    expect(picked?.stId).toBe("R-HSA-10");
  });

  it("is null when every pathway is about handling the drug", () => {
    expect(pickDrugPathway([{ stId: "R-HSA-1", name: "Transport of small molecules", hasDiagram: true }])).toBeNull();
    expect(pickDrugPathway([])).toBeNull();
  });
});

describe("isAdmePathway", () => {
  it("recognises the handling pathways by name", () => {
    for (const name of ["Aspirin ADME", "Metabolism of vitamins", "Transport of bile salts", "Drug excretion", "Phase I - Functionalization of compounds", "Biological oxidations"]) {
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
  it("asks Reactome's exporter for the diagram, with no selection parameters", () => {
    const url = diagramUrl("R-HSA-2162123");
    expect(url).toBe("https://reactome.org/ContentService/exporter/diagram/R-HSA-2162123.png?quality=5");
  });

  it("links the pathway in Reactome's own browser", () => {
    expect(pathwayBrowserUrl("R-HSA-1")).toBe("https://reactome.org/PathwayBrowser/#/R-HSA-1");
  });
});
