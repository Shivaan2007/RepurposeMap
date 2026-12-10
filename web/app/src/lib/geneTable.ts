export interface GeneRow {
  ensembl_id: string;
  approved_symbol: string;
  approved_name: string;
  overall_score: number;
  genetic_association_score?: number | null;
}

export type GeneSort = "rank" | "symbol" | "overall" | "genetic";

export interface GeneFilter {
  query: string;
  minScore: number;
  geneticOnly: boolean;
  sort: GeneSort;
}

/** Overall rank is the position in the list as Open Targets scored it (1 = strongest). */
export function filterGenes(genes: readonly GeneRow[], filter: GeneFilter): { gene: GeneRow; rank: number }[] {
  const needle = filter.query.trim().toLowerCase();
  const rows = genes
    .map((gene, index) => ({ gene, rank: index + 1 }))
    .filter(({ gene }) => {
      if (gene.overall_score < filter.minScore) return false;
      if (filter.geneticOnly && (gene.genetic_association_score ?? null) === null) return false;
      if (needle === "") return true;
      return (
        gene.approved_symbol.toLowerCase().includes(needle) ||
        gene.approved_name.toLowerCase().includes(needle) ||
        gene.ensembl_id.toLowerCase().includes(needle)
      );
    });
  if (needle !== "") {
    // Exact symbol first, then symbols that start with the text, then everything else in score order.
    const tier = (gene: GeneRow) => {
      const symbol = gene.approved_symbol.toLowerCase();
      return symbol === needle ? 0 : symbol.startsWith(needle) ? 1 : 2;
    };
    rows.sort((a, b) => tier(a.gene) - tier(b.gene) || a.rank - b.rank);
  }
  if (filter.sort === "symbol") rows.sort((a, b) => a.gene.approved_symbol.localeCompare(b.gene.approved_symbol));
  else if (filter.sort === "overall") rows.sort((a, b) => b.gene.overall_score - a.gene.overall_score);
  else if (filter.sort === "genetic") rows.sort((a, b) => (b.gene.genetic_association_score ?? -1) - (a.gene.genetic_association_score ?? -1));
  else if (needle === "") rows.sort((a, b) => a.rank - b.rank);
  return rows;
}

function csvCell(value: string): string {
  return /[",\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

export function genesToCsv(rows: readonly { gene: GeneRow; rank: number }[]): string {
  const header = "rank,symbol,name,ensembl_id,overall_score,genetic_association_score";
  const lines = rows.map(({ gene, rank }) =>
    [
      String(rank),
      csvCell(gene.approved_symbol),
      csvCell(gene.approved_name),
      gene.ensembl_id,
      String(gene.overall_score),
      gene.genetic_association_score == null ? "" : String(gene.genetic_association_score),
    ].join(","),
  );
  return [header, ...lines].join("\n") + "\n";
}
