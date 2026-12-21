"""``POST /api/v1/candidate-context`` -- Open Targets disease context for
each drug in a ranking: whether Open Targets records the drug as approved
or in clinical development for the disease, which proteins the drug acts
on, and how strongly Open Targets associates each of those proteins with
the disease.

Synchronous, and follows ``disease_biology.py``'s conventions exactly:
exactly one of ``disease_name``/``disease_id``; a name is resolved by Open
Targets' own search; an unknown disease is a 404 and a failed lookup a 502,
never a 200 that looks like "Open Targets has nothing". A drug whose name
does not map exactly to an Open Targets drug is returned unmatched (no
ChEMBL ID), which is a real answer and stays distinct from a failure.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from repurposemap.api.schemas import CandidateContextQuery, CandidateContextResponse
from repurposemap.biology import OpenTargetsAdapter, OpenTargetsError, OpenTargetsNotFoundError

router = APIRouter(prefix="/api/v1")


def get_open_targets_adapter() -> OpenTargetsAdapter:
    return OpenTargetsAdapter()


@router.post("/candidate-context", response_model=CandidateContextResponse)
def lookup_candidate_context(
    query: CandidateContextQuery,
    open_targets: OpenTargetsAdapter = Depends(get_open_targets_adapter),
) -> CandidateContextResponse:
    if (query.disease_name is None) == (query.disease_id is None):
        raise HTTPException(status_code=422, detail="exactly one of disease_name or disease_id must be given")
    if not any(name.strip() for name in query.drug_names):
        raise HTTPException(status_code=422, detail="drug_names must contain at least one non-empty name")

    resolved_from = None
    efo_id = query.disease_id
    if efo_id is None:
        try:
            resolved_from = open_targets.resolve_disease(query.disease_name, max_results=5)
        except OpenTargetsError as error:
            raise HTTPException(status_code=502, detail=f"Open Targets disease search failed: {error}") from error
        except Exception as error:  # noqa: BLE001 -- backstop, see disease_biology.py
            raise HTTPException(
                status_code=502, detail=f"Open Targets disease search failed: {type(error).__name__}: {error}"
            ) from error
        if not resolved_from:
            raise HTTPException(status_code=404, detail=f"Open Targets found no disease matching {query.disease_name!r}")
        efo_id = resolved_from[0].id

    try:
        context = open_targets.get_candidate_context(efo_id, query.drug_names)
    except OpenTargetsNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except OpenTargetsError as error:
        raise HTTPException(status_code=502, detail=f"Open Targets candidate-context lookup failed: {error}") from error
    except Exception as error:  # noqa: BLE001 -- backstop, see disease_biology.py
        raise HTTPException(
            status_code=502, detail=f"Open Targets candidate-context lookup failed: {type(error).__name__}: {error}"
        ) from error

    return CandidateContextResponse(context=context, resolved_from=resolved_from)
