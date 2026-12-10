"""``POST /api/v1/disease-genes`` -- every gene Open Targets associates
with a disease (often thousands), for the app's searchable gene table.

Same resolution and error conventions as ``/api/v1/disease-biology``: exactly
one of ``disease_name``/``disease_id``; 404 when nothing matches; 502 on an
Open Targets failure. A complete list takes a few seconds to assemble, so
finished lists are kept in a small in-memory cache (one hour, a handful of
diseases) -- repeat lookups, and the app's search-as-you-type, never hit
Open Targets again.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException

from repurposemap.api.disease_biology import get_open_targets_adapter
from repurposemap.api.schemas import DiseaseGenesQuery, DiseaseGenesResponse
from repurposemap.biology import DiseaseGeneList, OpenTargetsAdapter, OpenTargetsError, OpenTargetsNotFoundError

router = APIRouter(prefix="/api/v1")

CACHE_TTL_S = 3600
CACHE_MAX_DISEASES = 6
_cache: OrderedDict[str, tuple[float, DiseaseGeneList]] = OrderedDict()
_cache_lock = Lock()


def _cached(efo_id: str) -> DiseaseGeneList | None:
    with _cache_lock:
        entry = _cache.get(efo_id)
        if entry is None or time.monotonic() - entry[0] > CACHE_TTL_S:
            _cache.pop(efo_id, None)
            return None
        _cache.move_to_end(efo_id)
        return entry[1]


def _store(efo_id: str, genes: DiseaseGeneList) -> None:
    with _cache_lock:
        _cache[efo_id] = (time.monotonic(), genes)
        _cache.move_to_end(efo_id)
        while len(_cache) > CACHE_MAX_DISEASES:
            _cache.popitem(last=False)


@router.post("/disease-genes", response_model=DiseaseGenesResponse)
def lookup_disease_genes(
    query: DiseaseGenesQuery,
    open_targets: OpenTargetsAdapter = Depends(get_open_targets_adapter),
) -> DiseaseGenesResponse:
    if (query.disease_name is None) == (query.disease_id is None):
        raise HTTPException(status_code=422, detail="exactly one of disease_name or disease_id must be given")

    resolved_from = None
    efo_id = query.disease_id
    try:
        if efo_id is None:
            resolved_from = open_targets.resolve_disease(query.disease_name, max_results=5)
            if not resolved_from:
                raise HTTPException(
                    status_code=404, detail=f"Open Targets found no disease matching {query.disease_name!r}"
                )
            efo_id = resolved_from[0].id
        genes = _cached(efo_id)
        if genes is None:
            genes = open_targets.get_all_genes(efo_id)
            _store(efo_id, genes)
    except HTTPException:
        raise
    except OpenTargetsNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except OpenTargetsError as error:
        raise HTTPException(status_code=502, detail=f"Open Targets gene-list lookup failed: {error}") from error
    except Exception as error:  # noqa: BLE001 -- backstop, same reasoning as disease_biology.py
        raise HTTPException(
            status_code=502, detail=f"Open Targets gene-list lookup failed: {type(error).__name__}: {error}"
        ) from error

    return DiseaseGenesResponse(gene_list=genes, resolved_from=resolved_from)
