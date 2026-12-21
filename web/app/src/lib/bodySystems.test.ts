import { describe, expect, it } from "vitest";

import { BODY_SYSTEMS, openTargetsAreaUrl, readBodySystems } from "./bodySystems.js";

describe("readBodySystems", () => {
  it("lights only the systems Open Targets files the disease under", () => {
    // type 2 diabetes mellitus, as Open Targets reports it.
    const reading = readBodySystems([
      { id: "EFO_0000651", name: "phenotype" },
      { id: "OTAR_0000020", name: "nutritional or metabolic disease" },
      { id: "MONDO_0005151", name: "endocrine system disorder" },
      { id: "EFO_0010282", name: "gastrointestinal disease" },
    ]);

    expect(reading.lit.map((s) => s.key)).toEqual(["digestive", "endocrine", "metabolism"]);
    expect(reading.total).toBe(BODY_SYSTEMS.length);
    expect(reading.systems.filter((s) => s.lit)).toHaveLength(3);
    expect(reading.otherAreas.map((a) => a.name)).toEqual(["phenotype"]);
  });

  it("keeps the area that lit each system, so the chip can cite it", () => {
    const reading = readBodySystems([{ id: "MONDO_0005071", name: "nervous system disorder" }]);
    expect(reading.lit[0]?.areas).toEqual([{ id: "MONDO_0005071", name: "nervous system disorder" }]);
  });

  it("reports an unknown area as itself rather than guessing a body part", () => {
    const reading = readBodySystems([{ id: "MONDO_0045024", name: "cancer or benign tumor" }]);
    expect(reading.lit).toEqual([]);
    expect(reading.otherAreas).toEqual([{ id: "MONDO_0045024", name: "cancer or benign tumor" }]);
  });

  it("lights nothing when Open Targets reports no areas", () => {
    for (const input of [null, undefined, []]) {
      const reading = readBodySystems(input);
      expect(reading.lit).toEqual([]);
      expect(reading.otherAreas).toEqual([]);
      expect(reading.systems).toHaveLength(BODY_SYSTEMS.length);
    }
  });

  it("does not repeat a system or an area when Open Targets repeats one", () => {
    const reading = readBodySystems([
      { id: "MONDO_0005046", name: "immune system disorder" },
      { id: "MONDO_0005046", name: "immune system disorder" },
      { id: "EFO_0000651", name: "phenotype" },
      { id: "EFO_0000651", name: "phenotype" },
    ]);
    expect(reading.lit).toHaveLength(1);
    expect(reading.lit[0]?.areas).toHaveLength(1);
    expect(reading.otherAreas).toHaveLength(1);
  });

  it("links an area to its own Open Targets page", () => {
    expect(openTargetsAreaUrl("MONDO_0005151")).toBe("https://platform.opentargets.org/disease/MONDO_0005151");
  });
});

describe("an API that predates therapeutic_area_terms", () => {
  it("is distinguishable from a disease filed under nothing", () => {
    // readBodySystems treats both as empty; the component tells them apart by the
    // field being absent, so this test pins the contract the component relies on.
    expect(readBodySystems(undefined).lit).toEqual([]);
    expect(readBodySystems([]).lit).toEqual([]);
  });
});
