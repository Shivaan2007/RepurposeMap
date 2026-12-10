import type { components } from "@repurposemap/api-client";

type ExplanationPath = components["schemas"]["ExplanationPath"];

export interface ChainNode {
  id: string;
  name: string;
  type: string;
}

export interface ChainEdge {
  relation: string;
}

export interface PathChain {
  nodes: ChainNode[];
  edges: ChainEdge[];
  score: number | null;
}

/** A path as alternating nodes and relations, in the direction it was recorded (drug first, disease last). Steps that do not
 * join up are kept as written rather than reordered. */
export function chainFromPath(path: ExplanationPath): PathChain {
  const steps = path.steps ?? [];
  const first = steps[0];
  const nodes: ChainNode[] = first ? [{ id: first.source_id, name: first.source_name, type: first.source_type }] : [];
  const edges: ChainEdge[] = [];
  for (const step of steps) {
    edges.push({ relation: (step.display_relation ?? step.relation).replace(/_/g, " ") });
    nodes.push({ id: step.target_id, name: step.target_name, type: step.target_type });
  }
  return { nodes, edges, score: path.path_score ?? null };
}

/** Distinct intermediate entities (not the drug at the start or the disease at the end) across a candidate's paths. */
export function intermediates(paths: ExplanationPath[]): ChainNode[] {
  const seen = new Map<string, ChainNode>();
  for (const path of paths) {
    const { nodes } = chainFromPath(path);
    for (const node of nodes.slice(1, -1)) seen.set(node.id, node);
  }
  return [...seen.values()];
}
