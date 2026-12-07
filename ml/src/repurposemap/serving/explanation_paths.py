"""Attach graph-connectivity explanation paths to already-ranked candidates.

This only *describes* how a drug the model already ranked connects to the
disease in PrimeKG. It never changes a candidate's rank or score, and a path
is connectivity in a knowledge graph, not evidence that the drug works.

Rules, all reused from the path baseline rather than re-invented:

* Only edges the relation policy allows are used.
* Every direct drug-disease edge for the disease is hidden, so a known
  indication is never shown as its own explanation (leakage guard; the
  held-out diseases' true indications are still in the full graph).
* Paths are scored with ``repurposemap.scoring.path_quality`` and only valid
  ones are kept, best first. ``path_score`` is that heuristic, not a
  probability.
* Paths containing any "caution" hop (side-effect links, exposures, ontology
  parent-child hops, absent-phenotype links) are dropped by default. The path
  baseline penalises these; as an *explanation* a drug's side effect matching
  a disease symptom would mislead. ``exclude_caution=False`` keeps them.
* A drug with no valid path within ``max_length`` gets an empty list. That is
  shown honestly as "no path", never padded.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import networkx as nx

from repurposemap.graph.paths import find_paths_detailed
from repurposemap.scoring.hubs import NeighbourCounts
from repurposemap.scoring.path_quality import rank_paths
from repurposemap.scoring.relation_policy import RelationPolicy, policy_view

DEFAULT_EXPLANATION_MAX_LENGTH = 3
DEFAULT_PATHS_PER_CANDIDATE = 3


def explanation_paths_for(
    graph: nx.MultiDiGraph,
    disease_id: str,
    drug_ids: Iterable[str],
    *,
    max_length: int = DEFAULT_EXPLANATION_MAX_LENGTH,
    paths_per_candidate: int = DEFAULT_PATHS_PER_CANDIDATE,
    policy: RelationPolicy | None = None,
    neighbour_counts: Mapping[str, int] | None = None,
    time_limit_s: float = 5.0,
    max_edge_checks: int = 1_000_000,
    exclude_caution: bool = True,
) -> dict[str, list[dict]]:
    """Return ``{drug_id: [ExplanationPathRecord-shaped dict, ...]}``.

    Every requested drug is a key; its list may be empty."""

    policy = policy or RelationPolicy()
    if disease_id not in graph:
        raise ValueError(f"disease {disease_id!r} is not in the graph")
    if neighbour_counts is None:
        neighbour_counts = NeighbourCounts(graph, policy)

    drug_ids = list(drug_ids)
    # Hide every direct drug-disease edge, in both directions (the known answer).
    # Edges from genes, phenotypes etc. to the disease stay: they are the route.
    def _is_drug(node: str) -> bool:
        return graph.nodes[node].get("node_type") == "drug"

    hidden = {(disease_id, n) for n in graph.successors(disease_id) if _is_drug(n)} | {
        (n, disease_id) for n in graph.predecessors(disease_id) if _is_drug(n)
    }
    view = policy_view(graph, policy, hidden)

    out: dict[str, list[dict]] = {}
    for drug_id in drug_ids:
        if drug_id not in graph or drug_id == disease_id:
            out[drug_id] = []
            continue
        result = find_paths_detailed(
            view,
            drug_id,
            disease_id,
            max_length=max_length,
            max_paths=50,
            time_limit_s=time_limit_s,
            max_edge_checks=max_edge_checks,
        )
        ranked = rank_paths(result.paths, policy, neighbour_counts)
        if exclude_caution:
            ranked = [p for p in ranked if "caution" not in p.score.hop_categories]
        ranked = ranked[:paths_per_candidate]
        out[drug_id] = [
            {
                "steps": [
                    {
                        "source_id": step.source,
                        "source_name": step.source_name or step.source,
                        "source_type": step.source_type,
                        "relation": step.relation,
                        "display_relation": step.display_relation or None,
                        "target_id": step.target,
                        "target_name": step.target_name or step.target,
                        "target_type": step.target_type,
                    }
                    for step in path.steps
                ],
                "path_score": path.score.total_score,
            }
            for path in ranked
        ]
    return out
