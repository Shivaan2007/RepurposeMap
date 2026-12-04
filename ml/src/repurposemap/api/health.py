"""``GET /health`` -- liveness only (no graph load, no model check).
``GET /ready`` -- readiness: the precomputed ranking files load and validate."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from repurposemap.api.schemas import HealthResponse, ReadyResponse
from repurposemap.serving.loader import ServingArtifactError, list_supported_diseases
from repurposemap.api.version import API_VERSION

SERVICE_NAME = "repurposemap-api"

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    return HealthResponse(service=SERVICE_NAME, status="ok", api_version=API_VERSION)


@router.get("/ready", response_model=ReadyResponse)
def get_ready() -> ReadyResponse:
    try:
        served = len(list_supported_diseases())
    except ServingArtifactError as error:
        raise HTTPException(status_code=503, detail=f"Serving artifacts are not usable: {error}") from error
    return ReadyResponse(service=SERVICE_NAME, status="ready", api_version=API_VERSION, served_diseases=served)
