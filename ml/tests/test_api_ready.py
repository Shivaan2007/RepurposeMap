"""GET /ready -- readiness reads the serving artifacts (unlike /health)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from repurposemap.api import health  # noqa: E402
from repurposemap.api.app import app  # noqa: E402
from repurposemap.serving.loader import ServingArtifactError  # noqa: E402


def test_ready_reports_the_number_of_served_diseases(monkeypatch):
    monkeypatch.setattr(health, "list_supported_diseases", lambda: [object(), object()])
    response = TestClient(app).get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["served_diseases"] == 2


def test_ready_is_503_when_an_artifact_is_unusable(monkeypatch):
    def broken():
        raise ServingArtifactError("bad file")

    monkeypatch.setattr(health, "list_supported_diseases", broken)
    response = TestClient(app).get("/ready")
    assert response.status_code == 503
    assert "bad file" in response.json()["detail"]
