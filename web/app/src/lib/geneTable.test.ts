import { describe, expect, it } from "vitest";

import { filterGenes, genesToCsv } from "./geneTable.js";
import type { GeneRow } from "./geneTable.js";

const genes: GeneRow[] = [
  { ensembl_id: "ENSG1", approved_symbol: "BRCA2", approved_name: "BRCA2 DNA repair associated", overall_score: 0.9, genetic_association_score: 0.98 },
  { ensembl_id: "ENSG2", approved_symbol: "BRCA1", approved_name: "BRCA1 DNA repair associated", overall_score: 0.8, genetic_association_score: 0.9 },
  { ensembl_id: "ENSG3", approved_symbol: "TP53", approved_name: "tumor protein p53", overall_score: 0.5, genetic_association_score: null },
  { ensembl_id: "ENSG4", approved_symbol: "ABRA", approved_name: "actin binding Rho activating protein", overall_score: 0.1 },
];
const base = { query: "", minScore: 0, geneticOnly: false, sort: "rank" as const };

describe("filterGenes", () => {
  it("keeps score order and ranks by default", () => {
    expect(filterGenes(genes, base).map((row) => row.rank)).toEqual([1, 2, 3, 4]);
  });
  it("matches symbol, name or Ensembl id, exact symbol first", () => {
    expect(filterGenes(genes, { ...base, query: "brca1" }).map((row) => row.gene.approved_symbol)).toEqual(["BRCA1"]);
    expect(filterGenes(genes, { ...base, query: "abra" }).map((row) => row.gene.approved_symbol)).toEqual(["ABRA"]);
    expect(filterGenes(genes, { ...base, query: "p53" }).map((row) => row.gene.approved_symbol)).toEqual(["TP53"]);
    expect(filterGenes(genes, { ...base, query: "ensg4" }).map((row) => row.gene.approved_symbol)).toEqual(["ABRA"]);
  });
  it("keeps the true rank when filtered", () => {
    expect(filterGenes(genes, { ...base, query: "tp53" })[0]?.rank).toBe(3);
  });
  it("applies the minimum score and genetic-evidence filters", () => {
    expect(filterGenes(genes, { ...base, minScore: 0.6 })).toHaveLength(2);
    expect(filterGenes(genes, { ...base, geneticOnly: true })).toHaveLength(2);
  });
  it("sorts by symbol", () => {
    expect(filterGenes(genes, { ...base, sort: "symbol" })[0]?.gene.approved_symbol).toBe("ABRA");
  });
});

describe("genesToCsv", () => {
  it("quotes cells that need it and leaves a missing genetic score empty", () => {
    const csv = genesToCsv([{ gene: { ...genes[2]!, approved_name: 'name, with "quotes"' }, rank: 3 }]);
    expect(csv.split("\n")[1]).toBe('3,TP53,"name, with ""quotes""",ENSG3,0.5,');
  });
});
