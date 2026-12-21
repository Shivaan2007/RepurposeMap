"""Open Targets Platform adapter: disease/target-name resolution, the
disease-biology module (PLAN.md researcher workflow step 1), and the
target scorecard (step 2).

GraphQL queries against the public Open Targets Platform API
(``https://api.platform.opentargets.org/api/v4/graphql``, no API key
required):

- ``resolve_disease`` / ``resolve_target``: free-text name -> candidate
  IDs (EFO/MONDO for diseases, Ensembl for targets), via the API's own
  full-text ``search``.
- ``get_disease_biology``: for one disease ID, its targets ranked by
  genetic-association evidence (``orderByScore: "genetic_association
  desc"``), each with its Reactome pathways -- one round trip, no
  separate per-target fetch.
- ``get_candidate_context``: for one disease and a list of ranked drug
  names, each drug's Open Targets clinical stage for that disease, the
  proteins it acts on, and those proteins' association with the disease.
- ``get_target_scorecard``: for one target ID (no disease context),
  its tractability assessments, Open Targets' own target-prioritisation
  factors, and its highest-expressing tissues.

What a result means: Open Targets has integrated evidence (GWAS,
ClinVar, animal models, literature, ...) connecting this gene to this
disease (or, for a scorecard, characterizing the gene itself), scored
and ranked by its own pipeline. This is not a causal claim and never
substitutes for the actual evidence review PLAN.md's researcher
workflow is meant to support.

Failures are never turned into an empty result. A network error, a
non-200 reply, a GraphQL ``errors`` payload, or an unparseable body
raises ``OpenTargetsError``, so "the lookup failed" cannot be mistaken
for "Open Targets has nothing".

    adapter = OpenTargetsAdapter()
    matches = adapter.resolve_disease("pulmonary arterial hypertension")
    module = adapter.get_disease_biology(matches[0].id, max_targets=10)
    scorecard = adapter.get_target_scorecard(module.targets[0].ensembl_id)
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from repurposemap.biology.models import (
    CandidateContextSet,
    CandidateDiseaseContext,
    CandidateTarget,
    DiseaseBiologyModule,
    DiseaseGeneList,
    DiseaseMatch,
    GeneAssociation,
    Pathway,
    Phenotype,
    TargetAssociation,
    TargetMatch,
    TargetScorecard,
    TherapeuticArea,
    TissueExpression,
    TractabilityAssessment,
)

OPEN_TARGETS_GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"
MAX_RESULTS_LIMIT = 50
TOP_TISSUE_EXPRESSION_LIMIT = 10

_RESOLVE_DISEASE_QUERY = """
query ResolveDisease($q: String!, $size: Int!) {
  search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: $size}) {
    hits { id name score }
  }
}
"""

_RESOLVE_TARGET_QUERY = """
query ResolveTarget($q: String!, $size: Int!) {
  search(queryString: $q, entityNames: ["target"], page: {index: 0, size: $size}) {
    hits { id name score }
  }
}
"""

_TARGET_SCORECARD_QUERY = """
query TargetScorecard($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    approvedName
    tractability { label modality value }
    prioritisation { items { key value } }
    baselineExpression {
      rows { tissueBiosample { biosampleName } median unit }
    }
  }
}
"""

_DISEASE_BIOLOGY_QUERY = """
query DiseaseBiology($efoId: String!, $size: Int!) {
  disease(efoId: $efoId) {
    id
    name
    description
    therapeuticAreas { id name }
    phenotypes(page: {index: 0, size: 12}) { count rows { phenotypeHPO { id name } } }
    associatedTargets(page: {index: 0, size: $size}, orderByScore: "genetic_association desc") {
      count
      rows {
        score
        datatypeScores { id score }
        target {
          id
          approvedSymbol
          approvedName
          pathways { pathway pathwayId topLevelTerm }
        }
      }
    }
  }
}
"""

_ALL_GENES_QUERY = """
query AllGenes($efoId: String!, $size: Int!, $index: Int!) {
  disease(efoId: $efoId) {
    id
    name
    associatedTargets(page: {index: $index, size: $size}) {
      count
      rows {
        score
        datatypeScores { id score }
        target { id approvedSymbol approvedName }
      }
    }
  }
}
"""

_MAP_DRUG_NAMES_QUERY = """
query MapDrugNames($terms: [String!]!) {
  mapIds(queryTerms: $terms, entityNames: ["drug"]) {
    mappings { term hits { id name } }
  }
}
"""

_CANDIDATE_CONTEXT_QUERY = """
query CandidateContext($efoId: String!, $chemblIds: [String!]!) {
  disease(efoId: $efoId) {
    id
    name
    drugAndClinicalCandidates {
      count
      rows { maxClinicalStage drug { id } }
    }
  }
  drugs(chemblIds: $chemblIds) {
    id
    name
    mechanismsOfAction {
      rows { mechanismOfAction actionType targets { id approvedSymbol } }
    }
  }
}
"""

_TARGET_SCORES_FOR_DISEASE_QUERY = """
query TargetScoresForDisease($efoId: String!, $ensemblIds: [String!]!, $size: Int!) {
  disease(efoId: $efoId) {
    associatedTargets(Bs: $ensemblIds, page: {index: 0, size: $size}) {
      rows { score target { id } }
    }
  }
}
"""

MAX_CANDIDATE_CONTEXT_DRUGS = 50

ALL_GENES_PAGE_SIZE = 500
ALL_GENES_MAX_WORKERS = 6

Fetcher = Callable[[str, bytes, float], bytes]


class OpenTargetsError(Exception):
    """An Open Targets lookup failed. Never swallowed into an empty result."""


class OpenTargetsRequestError(OpenTargetsError):
    """The request did not complete: network error, timeout, HTTP error, or a GraphQL ``errors`` payload."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class OpenTargetsParseError(OpenTargetsError):
    """Open Targets replied, but the body was not the JSON that was expected."""


class OpenTargetsNotFoundError(OpenTargetsError):
    """The disease or target ID does not exist in Open Targets. Distinct
    from a request failure: the lookup completed, and Open Targets
    explicitly reported no such entity."""


def _urllib_post(url: str, body: bytes, timeout_s: float) -> bytes:
    request = urllib.request.Request(
        url, data=body, method="POST",
        headers={"User-Agent": "repurposemap/0.1 (research tool)", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return response.read()


class OpenTargetsAdapter:
    def __init__(
        self,
        *,
        url: str = OPEN_TARGETS_GRAPHQL_URL,
        timeout_s: float = 10.0,
        fetcher: Fetcher = _urllib_post,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._url = url
        self._timeout_s = timeout_s
        self._fetcher, self._now = fetcher, now

    def _graphql(self, query: str, variables: dict) -> dict:
        body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
        try:
            raw = self._fetcher(self._url, body, self._timeout_s)
        except urllib.error.HTTPError as error:
            raise OpenTargetsRequestError(f"Open Targets returned HTTP {error.code}", status=error.code) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise OpenTargetsRequestError(f"Open Targets request failed: {error}") from error

        try:
            payload = json.loads(raw)
        except ValueError as error:
            raise OpenTargetsParseError(f"Open Targets returned invalid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise OpenTargetsParseError("expected a JSON object")
        if payload.get("errors"):
            raise OpenTargetsRequestError(f"Open Targets reported GraphQL errors: {payload['errors']}")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise OpenTargetsParseError("response had no 'data' object")
        return data

    def resolve_disease(self, query: str, max_results: int = 5) -> list[DiseaseMatch]:
        if max_results < 1 or max_results > MAX_RESULTS_LIMIT:
            raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}")
        data = self._graphql(_RESOLVE_DISEASE_QUERY, {"q": query, "size": max_results})
        search = data.get("search")
        if not isinstance(search, dict) or "hits" not in search:
            raise OpenTargetsParseError("'search.hits' was missing from the response")
        return [DiseaseMatch(id=hit["id"], name=hit["name"], search_score=hit["score"]) for hit in search["hits"]]

    def get_disease_biology(self, efo_id: str, max_targets: int = 10) -> DiseaseBiologyModule:
        if max_targets < 1 or max_targets > MAX_RESULTS_LIMIT:
            raise ValueError(f"max_targets must be between 1 and {MAX_RESULTS_LIMIT}")
        data = self._graphql(_DISEASE_BIOLOGY_QUERY, {"efoId": efo_id, "size": max_targets})
        disease = data.get("disease")
        if disease is None:
            raise OpenTargetsNotFoundError(f"Open Targets has no disease with ID {efo_id!r}")

        associated = disease.get("associatedTargets") or {}
        total_associated_targets = associated.get("count")
        if not isinstance(total_associated_targets, int):
            # Missing or malformed, never defaulted to 0 -- that would be
            # indistinguishable from "zero associated targets", a real and
            # different fact Open Targets does sometimes report.
            raise OpenTargetsParseError("'disease.associatedTargets.count' was missing or not an integer")
        rows = associated.get("rows") or []
        phenotype_block = disease.get("phenotypes") or {}
        phenotype_count = phenotype_block.get("count") if isinstance(phenotype_block.get("count"), int) else None
        phenotypes = [
            Phenotype(hpo_id=hpo["id"], name=hpo["name"])
            for row in (phenotype_block.get("rows") or [])
            if isinstance((hpo := row.get("phenotypeHPO")), dict) and hpo.get("id") and hpo.get("name")
        ]
        targets = []
        for row in rows:
            target = row["target"]
            datatype_scores = {s["id"]: s["score"] for s in row.get("datatypeScores", [])}
            targets.append(
                TargetAssociation(
                    ensembl_id=target["id"],
                    approved_symbol=target["approvedSymbol"],
                    approved_name=target["approvedName"],
                    overall_score=row["score"],
                    genetic_association_score=datatype_scores.get("genetic_association"),
                    pathways=[
                        Pathway(pathway_id=p["pathwayId"], pathway=p["pathway"], top_level_term=p["topLevelTerm"])
                        for p in target.get("pathways", [])
                    ],
                )
            )

        return DiseaseBiologyModule(
            disease_id=disease["id"],
            disease_name=disease["name"],
            disease_description=disease.get("description"),
            therapeutic_areas=[a["name"] for a in (disease.get("therapeuticAreas") or []) if a.get("name")],
            therapeutic_area_terms=[
                TherapeuticArea(id=a["id"], name=a["name"])
                for a in (disease.get("therapeuticAreas") or [])
                if a.get("id") and a.get("name")
            ],
            total_phenotypes=phenotype_count,
            phenotypes=phenotypes,
            total_associated_targets=total_associated_targets,
            targets=targets,
            retrieved_at=self._now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def get_all_genes(
        self, efo_id: str, *, page_size: int = ALL_GENES_PAGE_SIZE, max_workers: int = ALL_GENES_MAX_WORKERS
    ) -> DiseaseGeneList:
        """Every associated gene for one disease, fetched page by page.

        The first page gives the total count; the remaining pages are
        fetched concurrently. If any page fails, the whole call fails --
        a silently truncated list would look like a complete one."""
        if page_size < 1:
            raise ValueError("page_size must be positive")

        def fetch(index: int) -> tuple[dict, list[dict]]:
            data = self._graphql(_ALL_GENES_QUERY, {"efoId": efo_id, "size": page_size, "index": index})
            disease = data.get("disease")
            if disease is None:
                raise OpenTargetsNotFoundError(f"Open Targets has no disease with ID {efo_id!r}")
            associated = disease.get("associatedTargets") or {}
            return disease, associated.get("rows") or []

        first, first_rows = fetch(0)
        total = (first.get("associatedTargets") or {}).get("count")
        if not isinstance(total, int):
            raise OpenTargetsParseError("'disease.associatedTargets.count' was missing or not an integer")
        pages = -(-total // page_size)
        rows = list(first_rows)
        if pages > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for _, page_rows in pool.map(fetch, range(1, pages)):
                    rows.extend(page_rows)
        if len(rows) != total:
            raise OpenTargetsParseError(f"expected {total} associated genes but received {len(rows)}")

        genes = []
        for row in rows:
            target = row["target"]
            datatype_scores = {s["id"]: s["score"] for s in row.get("datatypeScores", [])}
            genes.append(
                GeneAssociation(
                    ensembl_id=target["id"],
                    approved_symbol=target["approvedSymbol"],
                    approved_name=target["approvedName"],
                    overall_score=row["score"],
                    genetic_association_score=datatype_scores.get("genetic_association"),
                )
            )
        genes.sort(key=lambda gene: gene.overall_score, reverse=True)
        return DiseaseGeneList(
            disease_id=first["id"],
            disease_name=first["name"],
            total_associated_targets=total,
            genes=genes,
            retrieved_at=self._now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def get_candidate_context(self, efo_id: str, drug_names: list[str]) -> CandidateContextSet:
        """Open Targets context for each ranked drug against one disease:
        its clinical stage for that disease (if any), the proteins it acts
        on, and how strongly each protein is associated with the disease.

        A drug name is matched to an Open Targets drug only when one of the
        hits from Open Targets' own ID mapping has exactly that name (case
        aside). A near miss such as a related compound is never taken, so a
        drug with no exact match is reported as unmatched, not guessed.
        Three round trips at most, whatever the number of drugs."""
        if not drug_names:
            raise ValueError("drug_names must not be empty")
        if len(drug_names) > MAX_CANDIDATE_CONTEXT_DRUGS:
            raise ValueError(f"at most {MAX_CANDIDATE_CONTEXT_DRUGS} drug names per call")

        terms = list(dict.fromkeys(name.strip() for name in drug_names if name.strip()))
        matched: dict[str, tuple[str, str]] = {}
        if terms:
            data = self._graphql(_MAP_DRUG_NAMES_QUERY, {"terms": terms})
            mappings = (data.get("mapIds") or {}).get("mappings")
            if not isinstance(mappings, list):
                raise OpenTargetsParseError("'mapIds.mappings' was missing from the response")
            for mapping in mappings:
                term = str(mapping.get("term", "")).strip()
                for hit in mapping.get("hits") or []:
                    if str(hit.get("name", "")).casefold() == term.casefold():
                        matched[term.casefold()] = (hit["id"], hit["name"])
                        break

        chembl_ids = list(dict.fromkeys(chembl_id for chembl_id, _ in matched.values()))
        data = self._graphql(_CANDIDATE_CONTEXT_QUERY, {"efoId": efo_id, "chemblIds": chembl_ids})
        disease = data.get("disease")
        if disease is None:
            raise OpenTargetsNotFoundError(f"Open Targets has no disease with ID {efo_id!r}")
        clinical = disease.get("drugAndClinicalCandidates") or {}
        total_clinical = clinical.get("count")
        if not isinstance(total_clinical, int):
            raise OpenTargetsParseError("'disease.drugAndClinicalCandidates.count' was missing or not an integer")
        stage_by_drug = {
            row["drug"]["id"]: row["maxClinicalStage"]
            for row in (clinical.get("rows") or [])
            if isinstance(row.get("drug"), dict) and row["drug"].get("id") and row.get("maxClinicalStage")
        }

        mechanisms_by_drug: dict[str, list[tuple[str, str, str, str | None]]] = {}
        for drug in data.get("drugs") or []:
            if not isinstance(drug, dict) or not drug.get("id"):
                continue
            seen: set[str] = set()
            entries = []
            for row in (drug.get("mechanismsOfAction") or {}).get("rows") or []:
                for target in row.get("targets") or []:
                    if not target.get("id") or target["id"] in seen:
                        continue
                    seen.add(target["id"])
                    entries.append((target["id"], target.get("approvedSymbol") or target["id"], row.get("mechanismOfAction") or "", row.get("actionType")))
            mechanisms_by_drug[drug["id"]] = entries

        target_ids = list(dict.fromkeys(entry[0] for entries in mechanisms_by_drug.values() for entry in entries))
        scores: dict[str, float] = {}
        if target_ids:
            data = self._graphql(
                _TARGET_SCORES_FOR_DISEASE_QUERY, {"efoId": efo_id, "ensemblIds": target_ids, "size": len(target_ids)}
            )
            associated = ((data.get("disease") or {}).get("associatedTargets") or {}).get("rows")
            if not isinstance(associated, list):
                raise OpenTargetsParseError("'disease.associatedTargets.rows' was missing from the response")
            scores = {row["target"]["id"]: row["score"] for row in associated if isinstance(row.get("target"), dict)}

        candidates = []
        for name in drug_names:
            hit = matched.get(name.strip().casefold())
            if hit is None:
                candidates.append(CandidateDiseaseContext(drug_name=name))
                continue
            chembl_id, ot_name = hit
            targets = [
                CandidateTarget(
                    ensembl_id=ensembl_id, approved_symbol=symbol, mechanism_of_action=mechanism,
                    action_type=action_type, disease_association_score=scores.get(ensembl_id),
                )
                for ensembl_id, symbol, mechanism, action_type in mechanisms_by_drug.get(chembl_id, [])
            ]
            targets.sort(key=lambda t: -1.0 if t.disease_association_score is None else t.disease_association_score, reverse=True)
            candidates.append(
                CandidateDiseaseContext(
                    drug_name=name, chembl_id=chembl_id, open_targets_name=ot_name,
                    clinical_stage=stage_by_drug.get(chembl_id), targets=targets,
                )
            )

        return CandidateContextSet(
            disease_id=disease["id"],
            disease_name=disease["name"],
            total_clinical_candidates=total_clinical,
            candidates=candidates,
            retrieved_at=self._now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def resolve_target(self, query: str, max_results: int = 5) -> list[TargetMatch]:
        if max_results < 1 or max_results > MAX_RESULTS_LIMIT:
            raise ValueError(f"max_results must be between 1 and {MAX_RESULTS_LIMIT}")
        data = self._graphql(_RESOLVE_TARGET_QUERY, {"q": query, "size": max_results})
        search = data.get("search")
        if not isinstance(search, dict) or "hits" not in search:
            raise OpenTargetsParseError("'search.hits' was missing from the response")
        return [TargetMatch(id=hit["id"], name=hit["name"], search_score=hit["score"]) for hit in search["hits"]]

    def get_target_scorecard(self, ensembl_id: str) -> TargetScorecard:
        data = self._graphql(_TARGET_SCORECARD_QUERY, {"ensemblId": ensembl_id})
        target = data.get("target")
        if target is None:
            raise OpenTargetsNotFoundError(f"Open Targets has no target with ID {ensembl_id!r}")

        tractability = [
            TractabilityAssessment(label=t["label"], modality=t["modality"], value=t["value"])
            for t in target.get("tractability", [])
        ]

        prioritisation_factors = {}
        for item in (target.get("prioritisation") or {}).get("items", []):
            try:
                prioritisation_factors[item["key"]] = float(item["value"])
            except (TypeError, ValueError):
                pass  # a non-numeric factor value is dropped, never coerced into a misleading number

        rows = (target.get("baselineExpression") or {}).get("rows", [])
        scored_rows = [
            TissueExpression(tissue=row["tissueBiosample"]["biosampleName"], median=row["median"], unit=row["unit"])
            for row in rows
            if row.get("tissueBiosample") is not None and row.get("median") is not None
        ]
        top_tissue_expression = sorted(scored_rows, key=lambda r: r.median, reverse=True)[:TOP_TISSUE_EXPRESSION_LIMIT]

        return TargetScorecard(
            ensembl_id=target["id"],
            approved_symbol=target["approvedSymbol"],
            approved_name=target["approvedName"],
            tractability=tractability,
            prioritisation_factors=prioritisation_factors,
            top_tissue_expression=top_tissue_expression,
            retrieved_at=self._now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
