"""Full gene list: adapter paging (fake fetcher, no network) and
POST /api/v1/disease-genes. Gene symbols and IDs are invented (DEMO ...)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from repurposemap.biology.open_targets import OpenTargetsAdapter, OpenTargetsParseError

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from repurposemap.api import disease_genes  # noqa: E402
from repurposemap.api.app import app  # noqa: E402
from repurposemap.api.disease_biology import get_open_targets_adapter  # noqa: E402

TOTAL = 23


def _rows(start, stop):
    return [
        {
            "score": round(1 - i / 100, 4),
            "datatypeScores": [{"id": "genetic_association", "score": 0.5}] if i % 2 == 0 else [],
            "target": {"id": f"ENSGDEMO{i:04d}", "approvedSymbol": f"DEMO{i}", "approvedName": f"demo gene {i}"},
        }
        for i in range(start, stop)
    ]


def _fetcher(*, drop_last=False, calls=None):
    def fetch(url, body, timeout):
        variables = json.loads(body)["variables"]
        size, index = variables["size"], variables["index"]
        if calls is not None:
            calls.append(index)
        rows = _rows(index * size, min(TOTAL, (index + 1) * size))
        if drop_last and index == 2:
            rows = rows[:-1]
        data = {"disease": {"id": "MONDO_9", "name": "demo disease", "associatedTargets": {"count": TOTAL, "rows": rows}}}
        return json.dumps({"data": data}).encode()

    return fetch


def _adapter(fetcher):
    return OpenTargetsAdapter(fetcher=fetcher, now=lambda: datetime(2026, 12, 1, tzinfo=timezone.utc))


def test_all_pages_are_fetched_and_combined():
    calls = []
    result = _adapter(_fetcher(calls=calls)).get_all_genes("MONDO_9", page_size=10)
    assert sorted(calls) == [0, 1, 2]
    assert result.total_associated_targets == TOTAL
    assert len(result.genes) == TOTAL
    assert result.genes[0].approved_symbol == "DEMO0"
    assert result.genes[0].genetic_association_score == 0.5
    assert result.genes[1].genetic_association_score is None


def test_incomplete_list_raises_instead_of_returning_a_partial_one():
    with pytest.raises(OpenTargetsParseError):
        _adapter(_fetcher(drop_last=True)).get_all_genes("MONDO_9", page_size=10)


@pytest.fixture
def client():
    disease_genes._cache.clear()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    disease_genes._cache.clear()


class _Counting:
    def __init__(self):
        self.inner = _adapter(_fetcher())
        self.calls = 0

    def get_all_genes(self, efo_id):
        self.calls += 1
        return self.inner.get_all_genes(efo_id, page_size=10)


def test_endpoint_returns_all_genes_and_caches(client):
    stub = _Counting()
    app.dependency_overrides[get_open_targets_adapter] = lambda: stub
    for _ in range(2):
        response = client.post("/api/v1/disease-genes", json={"disease_id": "MONDO_9"})
        assert response.status_code == 200
        body = response.json()
        assert len(body["gene_list"]["genes"]) == TOTAL
        assert body["gene_list"]["total_associated_targets"] == TOTAL
    assert stub.calls == 1


def test_endpoint_requires_exactly_one_identifier(client):
    response = client.post("/api/v1/disease-genes", json={})
    assert response.status_code == 422
