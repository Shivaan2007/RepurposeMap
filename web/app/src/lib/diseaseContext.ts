/** Pure helpers for the disease context panel. Everything here is derived from
 * what Open Targets returned; nothing is inferred beyond counting. */

export interface PathwayLike {
  pathway_id: string;
  pathway: string;
}

export interface TargetWithPathways {
  approved_symbol: string;
  pathways?: PathwayLike[] | null;
}

export interface SharedPathway {
  pathwayId: string;
  name: string;
  /** Top genes (of those returned) that Open Targets places on this pathway. */
  genes: string[];
  url: string;
}

/** Reactome's own page for a pathway id (the diagram lives there). */
export function reactomeUrl(pathwayId: string): string {
  return `https://reactome.org/content/detail/${encodeURIComponent(pathwayId)}`;
}

/** Pathways shared by the most of the returned top genes, most shared first.
 * Ties keep the order of first appearance so the result is stable. */
export function sharedPathways(targets: TargetWithPathways[], limit = 6): SharedPathway[] {
  const byId = new Map<string, SharedPathway>();
  for (const target of targets) {
    const seen = new Set<string>();
    for (const pathway of target.pathways ?? []) {
      if (seen.has(pathway.pathway_id)) continue;
      seen.add(pathway.pathway_id);
      const entry = byId.get(pathway.pathway_id) ?? { pathwayId: pathway.pathway_id, name: pathway.pathway, genes: [], url: reactomeUrl(pathway.pathway_id) };
      entry.genes.push(target.approved_symbol);
      byId.set(pathway.pathway_id, entry);
    }
  }
  return [...byId.values()].sort((a, b) => b.genes.length - a.genes.length).slice(0, limit);
}

/** "Sentence case" a category such as "nutritional or metabolic disease" for display. */
export function categoryLabel(name: string): string {
  return name.length === 0 ? name : name[0]!.toUpperCase() + name.slice(1);
}
