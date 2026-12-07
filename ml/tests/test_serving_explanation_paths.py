"""Explanation paths attached to ranked candidates: connectivity only, never
the held-out indication itself, never a changed rank or score. Uses a tiny
hand-built graph (all names synthetic)."""

from __future__ import annotations

import networkx as nx
import pytest

from repurposemap.serving.explanation_paths import explanation_paths_for
from repurposemap.serving.schemas import ExplanationPathRecord


def _graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    for node, name, kind in [
        ("d1", "Drug One", "drug"), ("d2", "Drug Two", "drug"), ("d3", "Drug Three", "drug"),
        ("d4", "Drug Four", "drug"), ("fx", "Skin effect", "effect/phenotype"),
        ("p1", "Protein One", "gene/protein"), ("p2", "Protein Two", "gene/protein"),
        ("dis", "Disease X", "disease"),
    ]:
        g.add_node(node, name=name, node_type=kind)

    def edge(u, v, relation, display):
        g.add_edge(u, v, key=(relation, display), relation=relation, display_relation=display)

    edge("d1", "p1", "drug_protein", "target")
    edge("p1", "dis", "disease_protein", "associated with")
    edge("d2", "p1", "drug_protein", "target")
    edge("d2", "dis", "indication", "indication")  # the known answer: must never appear as a path
    edge("d4", "fx", "drug_effect", "side effect")  # caution hop: a side effect is not a mechanism
    edge("fx", "dis", "disease_phenotype_positive", "phenotype present")
    edge("d3", "p2", "drug_protein", "target")  # p2 does not reach the disease
    return g


def test_connected_drug_gets_a_valid_path_that_validates_against_the_serving_schema():
    result = explanation_paths_for(_graph(), "dis", ["d1"])
    paths = result["d1"]
    assert len(paths) == 1
    record = ExplanationPathRecord.model_validate(paths[0])
    assert [s.source_id for s in record.steps] == ["d1", "p1"]
    assert record.steps[-1].target_id == "dis"
    assert record.path_score is not None


def test_direct_indication_edge_is_never_used_as_an_explanation():
    # d2 has a direct (excluded) indication edge AND a mechanistic route; only the route may appear.
    paths = explanation_paths_for(_graph(), "dis", ["d2"])["d2"]
    assert paths
    for path in paths:
        assert len(path["steps"]) >= 2
        assert all(step["relation"] != "indication" for step in path["steps"])


def test_a_drug_with_no_route_gets_an_empty_list_not_a_made_up_one():
    assert explanation_paths_for(_graph(), "dis", ["d3"])["d3"] == []


def test_every_requested_drug_is_a_key_including_unknown_ones():
    result = explanation_paths_for(_graph(), "dis", ["d1", "ghost"])
    assert set(result) == {"d1", "ghost"}
    assert result["ghost"] == []


def test_unknown_disease_is_an_error():
    with pytest.raises(ValueError):
        explanation_paths_for(_graph(), "nope", ["d1"])


def test_side_effect_only_routes_are_dropped_by_default_but_can_be_kept():
    assert explanation_paths_for(_graph(), "dis", ["d4"])["d4"] == []
    kept = explanation_paths_for(_graph(), "dis", ["d4"], exclude_caution=False)["d4"]
    assert kept and kept[0]["steps"][0]["relation"] == "drug_effect"
