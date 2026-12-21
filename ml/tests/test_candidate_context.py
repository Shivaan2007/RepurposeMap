"""Open Targets candidate context: the adapter with mocked HTTP and the
``/api/v1/candidate-context`` route with a stub adapter. No network.

Drug names, ChEMBL/Ensembl IDs, symbols and scores are invented (DEMO ...)
and say nothing about any real drug, gene or disease."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from repurposemap.biology import CandidateContextSet, CandidateDiseaseContext, DiseaseMatch
from repurposemap.biology.open_targets import (
    MAX_CANDIDATE_CONTEXT_DRUGS,
    OpenTargetsAdapter,
    OpenTargetsNotFoundError,
    OpenTargetsParseError,
    OpenTargetsRequestError,
)


def reply(data):
    return json.dumps({"data": data}).encode()


class FakeFetcher:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, url, body, timeout_s):
        self.calls.append(json.loads(body))
        return self.replies.pop(0)


def make_adapter(fetcher):
    return OpenTargetsAdapter(fetcher=fetcher, now=lambda: datetime(2026, 10, 29, 12, 0, tzinfo=timezone.utc))


MAPPINGS = reply({"mapIds": {"mappings": [
    {"term": "Demodrugone", "hits": [{"id": "CHEMBL_D1", "name": "DEMODRUGONE"}]},
    # Only a related compound comes back: must not be taken as a match.
    {"term": "Demodrugtwo", "hits": [{"id": "CHEMBL_X", "name": "DEMODRUGTWO ACETATE"}]},
    {"term": "Demodrugthree", "hits": [{"id": "CHEMBL_OTHER", "name": "OTHERDRUG"}, {"id": "CHEMBL_D3", "name": "demodrugthree"}]},
]}})

CONTEXT = reply({
    "disease": {
        "id": "MONDO_DEMO", "name": "demo disease",
        "drugAndClinicalCandidates": {"count": 42, "rows": [
            {"maxClinicalStage": "PHASE_2", "drug": {"id": "CHEMBL_D1"}},
            {"maxClinicalStage": "APPROVAL", "drug": {"id": "CHEMBL_UNRELATED"}},
        ]},
    },
    "drugs": [
        {"id": "CHEMBL_D1", "name": "DEMODRUGONE", "mechanismsOfAction": {"rows": [
            {"mechanismOfAction": "DEMO receptor A antagonist", "actionType": "ANTAGONIST", "targets": [{"id": "ENSG_A", "approvedSymbol": "DEMOA"}]},
            {"mechanismOfAction": "DEMO receptor B antagonist", "actionType": "ANTAGONIST", "targets": [{"id": "ENSG_B", "approvedSymbol": "DEMOB"}, {"id": "ENSG_A", "approvedSymbol": "DEMOA"}]},
        ]}},
        {"id": "CHEMBL_D3", "name": "DEMODRUGTHREE", "mechanismsOfAction": None},
    ],
})

SCORES = reply({"disease": {"associatedTargets": {"rows": [{"score": 0.4, "target": {"id": "ENSG_B"}}]}}})


def test_candidate_context_matches_exact_names_and_reports_stage_and_targets():
    fetcher = FakeFetcher(MAPPINGS, CONTEXT, SCORES)
    result = make_adapter(fetcher).get_candidate_context("MONDO_DEMO", ["Demodrugone", "Demodrugtwo", "Demodrugthree"])

    assert result.disease_id == "MONDO_DEMO"
    assert result.total_clinical_candidates == 42
    assert result.retrieved_at == "2026-10-29T12:00:00Z"
    one, two, three = result.candidates
    assert (one.chembl_id, one.clinical_stage) == ("CHEMBL_D1", "PHASE_2")
    # Associated target first; an unassociated target is None, never 0, and listed once.
    assert [(t.approved_symbol, t.disease_association_score) for t in one.targets] == [("DEMOB", 0.4), ("DEMOA", None)]
    assert two == CandidateDiseaseContext(drug_name="Demodrugtwo")
    assert (three.chembl_id, three.clinical_stage, three.targets) == ("CHEMBL_D3", None, [])

    assert fetcher.calls[1]["variables"]["chemblIds"] == ["CHEMBL_D1", "CHEMBL_D3"]
    assert sorted(fetcher.calls[2]["variables"]["ensemblIds"]) == ["ENSG_A", "ENSG_B"]


def test_candidate_context_skips_the_score_query_when_no_drug_has_a_target():
    mappings = reply({"mapIds": {"mappings": [{"term": "Nothing", "hits": []}]}})
    context = reply({"disease": {"id": "MONDO_DEMO", "name": "demo", "drugAndClinicalCandidates": {"count": 0, "rows": []}}, "drugs": []})
    fetcher = FakeFetcher(mappings, context)
    result = make_adapter(fetcher).get_candidate_context("MONDO_DEMO", ["Nothing"])
    assert len(fetcher.calls) == 2
    assert result.candidates[0].chembl_id is None


def test_candidate_context_raises_not_found_for_a_missing_disease():
    fetcher = FakeFetcher(MAPPINGS, reply({"disease": None, "drugs": []}))
    with pytest.raises(OpenTargetsNotFoundError):
        make_adapter(fetcher).get_candidate_context("MONDO_NOPE", ["Demodrugone"])


def test_candidate_context_raises_rather_than_defaulting_a_missing_count():
    context = reply({"disease": {"id": "MONDO_DEMO", "name": "demo", "drugAndClinicalCandidates": None}, "drugs": []})
    with pytest.raises(OpenTargetsParseError):
        make_adapter(FakeFetcher(MAPPINGS, context)).get_candidate_context("MONDO_DEMO", ["Demodrugone"])


def test_candidate_context_surfaces_graphql_errors():
    fetcher = FakeFetcher(json.dumps({"errors": [{"message": "boom"}]}).encode())
    with pytest.raises(OpenTargetsRequestError):
        make_adapter(fetcher).get_candidate_context("MONDO_DEMO", ["Demodrugone"])


@pytest.mark.parametrize("names", [[], ["x"] * (MAX_CANDIDATE_CONTEXT_DRUGS + 1)])
def test_candidate_context_rejects_bad_list_sizes(names):
    with pytest.raises(ValueError):
        make_adapter(FakeFetcher()).get_candidate_context("MONDO_DEMO", names)


# ---------------------------------------------------------------- the route

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from repurposemap.api.app import app  # noqa: E402
from repurposemap.api.candidate_context import get_open_targets_adapter  # noqa: E402


class _StubAdapter:
    def __init__(self, *, matches=None, error=None):
        self.matches, self.error, self.calls = matches, error, []

    def resolve_disease(self, query, max_results=5):
        return self.matches

    def get_candidate_context(self, efo_id, drug_names):
        self.calls.append((efo_id, drug_names))
        if self.error is not None:
            raise self.error
        return CandidateContextSet(
            disease_id=efo_id, disease_name="demo disease", total_clinical_candidates=3,
            candidates=[CandidateDiseaseContext(drug_name=name) for name in drug_names], retrieved_at="2026-10-29T12:00:00Z",
        )


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_route_resolves_a_name_and_returns_context_in_order(client):
    stub = _StubAdapter(matches=[DiseaseMatch(id="MONDO_DEMO", name="demo disease", search_score=1.0)])
    app.dependency_overrides[get_open_targets_adapter] = lambda: stub
    response = client.post("/api/v1/candidate-context", json={"disease_name": "demo", "drug_names": ["B", "A"]})
    assert response.status_code == 200
    body = response.json()
    assert [c["drug_name"] for c in body["context"]["candidates"]] == ["B", "A"]
    assert body["resolved_from"][0]["id"] == "MONDO_DEMO"
    assert stub.calls == [("MONDO_DEMO", ["B", "A"])]


@pytest.mark.parametrize(
    "payload",
    [
        {"drug_names": ["A"]},
        {"disease_name": "x", "disease_id": "y", "drug_names": ["A"]},
        {"disease_id": "y", "drug_names": []},
        {"disease_id": "y", "drug_names": ["  "]},
        {"disease_id": "y", "drug_names": ["A"] * 51},
    ],
)
def test_route_rejects_bad_requests(client, payload):
    app.dependency_overrides[get_open_targets_adapter] = lambda: _StubAdapter()
    assert client.post("/api/v1/candidate-context", json=payload).status_code == 422


def test_route_unresolvable_name_is_a_404(client):
    app.dependency_overrides[get_open_targets_adapter] = lambda: _StubAdapter(matches=[])
    assert client.post("/api/v1/candidate-context", json={"disease_name": "nope", "drug_names": ["A"]}).status_code == 404


@pytest.mark.parametrize(
    ("error", "status"),
    [(OpenTargetsNotFoundError("gone"), 404), (OpenTargetsRequestError("down"), 502), (KeyError("shape"), 502)],
)
def test_route_failures_are_never_a_200(client, error, status):
    app.dependency_overrides[get_open_targets_adapter] = lambda: _StubAdapter(error=error)
    assert client.post("/api/v1/candidate-context", json={"disease_id": "MONDO_DEMO", "drug_names": ["A"]}).status_code == status
